"""Phase 8. Check each frozen pruning point without changing the baseline runner."""

import csv
import hashlib
import json
import platform
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .bounds import NAMES, compute_bounds, proof_source, signed_width
from .config import SEED
from .export import INT8, export_model, model_source, write_json
from .train import FLOAT, ROOT, RESULTS

LEAN = ROOT / "lean"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def location(row):
    if row.get("smoke") and not row["step"]:
        return INT8 / "smoke", "SmokeBaseline"
    module = f"Step{row['step']:02d}" if row["step"] else "Baseline"
    root = INT8 / "smoke" if row.get("smoke") else INT8
    return root / Path(row["checkpoint"]).stem, module


def sources(row):
    folder, module = location(row)
    model = read(folder / "model.json")
    if model["name"] != folder.name:
        raise ValueError("Incorrect model name")
    root = folder if row.get("smoke") else LEAN
    return {
        root / "RadioProof/Model" / f"{module}.lean": model_source(model, module, row["channels"]),
        root / "RadioProof/Proofs" / f"{module}.lean": proof_source(model, module),
    }


def build_and_run(row):
    folder, module = location(row)
    generated = sources(row)
    for path, src in generated.items():
        if module == "Baseline":
            if path.read_text(encoding="utf-8") != src:
                raise ValueError(f"Baseline source changed: {path}")
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(src, encoding="utf-8", newline="\n")
    # Isolate each build so the timer includes its full proof and runner compilation.
    with TemporaryDirectory() as tmp:
        project = Path(tmp) / "lean"
        shutil.copytree(LEAN, project, ignore=shutil.ignore_patterns(".lake", "build", "Model", "Proofs"))
        for source in generated:
            dst = project / source.relative_to(folder if row.get("smoke") else LEAN)
            dst.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, dst)
        for filename in ("Main.lean", "RadioProof.lean"):
            path = project / filename
            path.write_text(path.read_text(encoding="utf-8").replace("Baseline", module), encoding="utf-8")
        print(f"{module}: building", flush=True)
        start = perf_counter()
        build = subprocess.run(["lake", "build"], cwd=project, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, encoding="utf-8", timeout=900)
        elapsed = perf_counter() - start
        if build.returncode or elapsed >= 900 or f"Built RadioProof.Proofs.{module}" not in build.stdout:
            raise RuntimeError(build.stdout)
        print(f"{module}: built in {elapsed:.2f}s, running vectors", flush=True)
        start = perf_counter()
        run = subprocess.run([project / ".lake/build/bin/radioproof.exe", folder / "test_vectors.json"],
                             cwd=project, stdout=subprocess.PIPE, encoding="utf-8", check=True)
        seconds = perf_counter() - start
    expected = read(folder / "test_vectors.json")
    outputs = [json.loads(line) for line in run.stdout.splitlines()]
    logits = np.asarray([v["logits"] for v in outputs])
    predictions = np.asarray([v["argmax"] for v in outputs])
    if logits.shape != (1000, 11) or logits.dtype.kind != "i":
        raise ValueError("Incorrect Lean logit shape or dtype")
    np.testing.assert_array_equal(logits, expected["logits"])
    np.testing.assert_array_equal(predictions, expected["argmax"])
    np.testing.assert_array_equal(predictions, logits.argmax(axis=1))
    for name in NAMES:
        np.testing.assert_array_equal([r["activations"][name] for r in outputs[:50]],
                                      expected["activations_first50"][name])
    return {"build_seconds": elapsed, "build_log": build.stdout, "run_seconds": seconds,
            "vectors": len(outputs), "logits": logits.size,
            "logit_mismatches": int(np.count_nonzero(logits != expected["logits"])),
            "argmax_mismatches": int(np.count_nonzero(predictions != expected["argmax"]))}


def audit(log, module):
    pattern = r"'(RadioProof[.\w]+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])"
    checks = {n: [x.strip() for x in deps.split(",") if x.strip()]
              for n, deps in re.findall(pattern, log)}
    expected = {"RadioProof." + n for n in ("term_mem_range", "prefix_sum_mem_range",
                "prefix_enclosed", "check_sound", "layer_sound", "interval_sound", "requant_sound")}
    for i in range(1, 6):
        for suffix in ("certificate", "int32_safe", "width_safe", "interval", "requant_int64_safe"):
            if i < 5 or suffix != "requant_int64_safe":
                expected.add(f"RadioProof.{module}.layer{i}_{suffix}")
    if module == "Baseline":
        expected.update({"RadioProof.Baseline.layer1_witness", "RadioProof.Baseline.layer3_tamper_rejected"})
    if set(checks) != expected or any(set(v) - {"propext", "Classical.choice", "Quot.sound"}
                                     for v in checks.values()):
        raise ValueError(f"Unexpected theorem audit: {checks}")
    return checks


def verify(row):
    folder, module = location(row)
    validation = folder / ("phase4.json" if module == "SmokeBaseline" else "validation.json")
    val = read(validation)
    if ((not val["T4_4"] and not row.get("smoke")) or val.get("vectors") != 1000
            or any(val["mismatches"].values())):
        raise ValueError(f"Missing or failed Phase 4 checks for {module}")
    result = build_and_run(row)
    result["audits"] = audit(result["build_log"], module)
    widths = {n: int(b) for n, b in re.findall(r"WIDTH (\w+) (\d+)", result["build_log"])}
    bounds = compute_bounds(read(folder / "model.json"))
    if widths != {k: v["bits"] for k, v in bounds.items()}:
        raise ValueError(f"Lean/Python mismatch: {widths} vs {bounds}")
    for name, limits in bounds.items():
        layer = val["layers"][name]
        low, high = layer["min_prefix"], layer["max_prefix"]
        limits["observed_bits"] = signed_width(low, high)
        if not (limits["lo"] <= low <= high <= limits["hi"] and limits["observed_bits"] <= widths[name]):
            raise ValueError(f"Observed prefix outside proof: {module} {name}")
    paths = [*sources(row), folder / "model.json", folder / "test_vectors.json", validation]
    result.update(step=row["step"], seed=SEED, versions=val["versions"], python=platform.python_version(),
                  lean=subprocess.check_output(["lean", "--version"], cwd=LEAN, text=True).strip(),
                  bounds=bounds, lean_widths=widths, validation=val,
                  sha256={path.relative_to(ROOT).as_posix(): digest(path) for path in paths})
    write_json(folder / "verification.json", result)
    print(f"{module}: verified {widths}", flush=True)
    return result


def table_row(row, result):
    vals = result["validation"]
    data = {key: row[key] for key in ("step", "channels", "params", "macs", "accepted",
                                      "selected", "val_P", "test_P", "val_overall", "test_overall")}
    data.update(int8_val_P=vals["int8_val"]["P"], int8_val_overall=vals["int8_val"]["overall"])
    for name in NAMES:
        data[f"{name}_proven_bits"] = result["lean_widths"][name]
        data[f"{name}_observed_bits"] = result["bounds"][name]["observed_bits"]
    return data


def summarize():
    pruning = read(RESULTS / "phase7.json")
    rows, evidence = [], []
    for row in pruning["steps"]:
        folder, module = location(row)
        result = read(folder / "verification.json")
        val = result["validation"]
        if (result["step"] != row["step"] or val["checkpoint_sha256"] != row["checkpoint_sha256"]
                or digest(FLOAT / row["checkpoint"]) != row["checkpoint_sha256"]
                or val["split_sha256"] != pruning["split_sha256"]):
            raise ValueError(f"Stale checkpoint evidence for {module}")
        for relative, sha in result["sha256"].items():
            if digest(ROOT / relative) != sha:
                raise ValueError(f"Artifact changed: {relative}")
        rows.append(table_row(row, result))
        evidence.append(result)
    with (RESULTS / "trajectory.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    from .plots import trajectory_plots

    plots = trajectory_plots(rows, pruning["threshold"], RESULTS)
    report = {"seed": SEED, "python": platform.python_version(),
              "versions": evidence[0]["versions"], "lean": evidence[0]["lean"],
              "selected_step": pruning["selected_step"], "models": evidence,
              "plots": plots, "model_count": len(rows), "layer_count": len(rows)*len(NAMES),
              "vectors": sum(item["vectors"] for item in evidence),
              "logits": sum(item["logits"] for item in evidence),
              "longest_build_seconds": max(item["build_seconds"] for item in evidence)}
    write_json(RESULTS / "phase8.json", report)


def run_trajectory(*, smoke=False):
    if smoke:
        row = {**read(FLOAT / "smoke/phase7.json")["steps"][-1], "smoke": True}
        export_model(smoke=True, point=row)
        verify(row)
        return
    pruning = read(RESULTS / "phase7.json")
    rows = sorted(pruning["steps"], key=lambda r: (not r["selected"], r["step"]))
    for row in rows:
        if not export_model(point=row):
            raise SystemExit(f"PTQ failed at step {row['step']}. Stop for human review.")
        verify(row)
    summarize()
