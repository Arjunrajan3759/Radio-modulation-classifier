"""Check published results and isolated smoke evidence."""

import hashlib
import re
import subprocess

import numpy as np

from .config import SEED, PRUNE_TOLERANCE_PTS
from .data import PROCESSED
from .trajectory import FLOAT, INT8, RESULTS, ROOT, audit, digest, read, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def smoke_inputs():
    # Normalize checkout line endings before comparing fresh-clone evidence.
    commands = (ROOT / "README.md").read_text(encoding="utf-8").split("```powershell\n")[1].split("```")[0]
    files = [*sorted((ROOT / "python/radioproof").glob("*.py")),
             *sorted((ROOT / "lean/RadioProof").glob("*.lean")),
             ROOT / "lean/Main.lean", ROOT / "lean/RadioProof.lean", ROOT / "lean/lean-toolchain",
             ROOT / "lean/lakefile.lean", ROOT / "requirements.txt", ROOT / "pyproject.toml"]
    return {"commands": commands, "sources": {
        path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_text(encoding="utf-8").encode()).hexdigest()
        for path in files}}


def smoke_report():
    base = read(FLOAT / "smoke/baseline.json")
    pruning = read(FLOAT / "smoke/phase7.json")
    split = PROCESSED / "smoke/split.npz"
    with np.load(split, allow_pickle=False) as data:
        sizes = {key: len(data[key]) for key in data.files}
    require(sizes == {"train": 6600, "val": 2200, "test": 2200}, "Expected a 5% split")
    require(base["smoke"] and base["epochs"] == 1 and pruning["smoke"]
            and len(pruning["steps"]) == 2
            and [a["epochs"] for a in pruning["steps"][1]["attempts"]] == [1],
            "Expected one smoke training and tuning epoch")
    result = dict(seed=SEED, versions=base["versions"], python=base["python"],
                  sizes=sizes, epochs=base["epochs"], models={}, **smoke_inputs())
    for row, folder, module in zip(pruning["steps"], ("", "step_01"), ("SmokeBaseline", "Step01"), strict=True):
        item = read(INT8 / "smoke" / folder / "verification.json")
        val = item["validation"]
        require(val["smoke"] and val["split_sha256"] == digest(split) == pruning["split_sha256"]
                and val["checkpoint_sha256"] == row["checkpoint_sha256"] == digest(FLOAT / "smoke" / row["checkpoint"])
                and val["int8_val"]["samples"] == sizes["val"] and not any(val["mismatches"].values())
                and item["vectors"] == 1000 and item["logit_mismatches"] == item["argmax_mismatches"] == 0
                and audit(item["build_log"], module) == item["audits"], f"Invalid smoke evidence for {module}")
        for path, sha in item["sha256"].items():
            require(digest(ROOT / path) == sha, f"Changed smoke file {path}")
        result["lean"] = item["lean"]
        result["models"][module] = {key: item[key] for key in
                                    ("vectors", "build_seconds", "lean_widths", "logit_mismatches", "argmax_mismatches")}
    write_json(INT8 / "smoke/report.json", result)
    return result


def result_text(pruning, proof):
    selected = pruning["selected_step"]
    lines = [
        "P is top-1 accuracy on synthetic examples at SNR ≥ 0 dB. Selection uses float validation P.",
        "",
        "| Model | Parameters | MACs per input | Float validation P | Float test P | INT8 validation P |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for i, label in [(0, "Baseline"), (selected, f"Smallest found (step {selected})")]:
        row = pruning["steps"][i]
        val = proof["models"][i]["validation"]["int8_val"]
        lines.append(f"| {label} | {row['params']:,} | {row['macs']:,} | {row['val_P']:.2%} | "
                     f"{row['test_P']:.2%} | {val['P']:.2%} |")
    lines.extend(["", f"The selected model uses {pruning['params_reduction']:.2%} fewer parameters "
                  f"and {pruning['macs_reduction']:.2%} fewer MACs per input.", "",
                  "| Signed bits per layer | Conv1 | Conv2 | Conv3 | Dense1 | Dense2 |",
                  "|---|---:|---:|---:|---:|---:|"])
    for i, label in [(0, "Baseline"), (selected, "Selected")]:
        model = proof["models"][i]
        for kind, key in [("proven", "bits"), ("observed on validation", "observed_bits")]:
            values = " | ".join(str(model["bounds"][name][key]) for name in
                                ("conv1", "conv2", "conv3", "dense1", "dense2"))
            lines.append(f"| {label}, {kind} | {values} |")
    lines.extend(["", f"Across {proof['model_count']} checkpoints, the longest clean Lean build took "
                  f"{proof['longest_build_seconds']:.2f} seconds. Python and Lean agreed on all "
                  f"{proof['logits']:,} logits across these runs.", "",
                  "[All checkpoints](results/trajectory.csv) · [Accuracy](results/params_vs_val_p.png) · "
                  "[Proven widths](results/proven_width_vs_channels.png) · "
                  "[Observed widths](results/observed_vs_proven.png)"])
    return "\n".join(lines)


# Exact reviewed sentences. Any new assertion needs its own evidence mapping.
CLAIMS = {
    "A small radio-modulation classifier, pruned and quantized to INT8, executed in Lean 4, with a machine-checked proof that its multiply-accumulate sums cannot overflow.": "C3",
    "1. Trains a 1D CNN on [RadioML 2016.10a](https://www.deepsig.ai/datasets) (11 modulation types, SNR from -20 to +18 dB; synthetic data).": "C1",
    "2. Prunes whole filters and neurons, retraining after each step, until validation accuracy at SNR >= 0 dB drops more than 3 points below the baseline.": "C1",
    "3. Quantizes the networks to INT8 with a fixed integer arithmetic contract.": "C2",
    "4. Runs the INT8 network in Lean 4 and checks it matches a Python integer reference bit for bit.": "C2",
    "5. Proves in Lean that for **every** INT8 input, every partial sum in every MAC stays inside the accumulator range, and reports the **smallest accumulator width** that can be proven safe for each layer.": "C3/C4",
}


def check_claims(text, pruning, proof):
    intro, rest = text.split("## What this project does\n", 1)
    sentences = [s for s in (intro + rest.split("## ", 1)[0]).splitlines() if s and not s.startswith("#")]
    require(sentences == list(CLAIMS), "Unreviewed README claim")
    phases = (ROOT / "PHASES.md").read_text(encoding="utf-8")
    for phase in range(9):
        require(re.search(rf"^## Phase {phase} .*\n- \[x\] done", phases, re.M), f"Missing Phase {phase}")
    rows = pruning["steps"]
    chosen = pruning["selected_step"]
    require(chosen == proof["selected_step"] == min(
        (r for r in rows if r["val_P"] >= pruning["threshold"]), key=lambda r: r["params"])["step"]
        and pruning["threshold"] == pruning["val_P0"] - PRUNE_TOLERANCE_PTS / 100, "C1 selection")
    run = read(RESULTS / "phase5.json")["gates"]["T5.1"]
    require(run["vectors"] == 1000 and run["logit_mismatches"] == run["argmax_mismatches"] == 0, "C2")
    widths = read(RESULTS / "phase6.json")["gates"]["T6.7"]
    require(widths["lean"] == proof["models"][0]["lean_widths"], "C4 baseline")
    for row, item in zip(rows, proof["models"], strict=True):
        module = f"Step{row['step']:02d}" if row["step"] else "Baseline"
        require(item["step"] == row["step"] and item["validation"]["T4_4"]
                and item["validation"]["checkpoint_sha256"] == row["checkpoint_sha256"]
                and item["logit_mismatches"] == item["argmax_mismatches"] == 0
                and item["vectors"] == run["vectors"] and item["logits"] == run["logits"]
                and audit(item["build_log"], module) == item["audits"]
                and item["lean_widths"] == {k: b["bits"] for k, b in item["bounds"].items()}
                and max(item["lean_widths"].values()) <= 32, f"C2-C4 {module}")
    require(proof["model_count"] == len(rows) and proof["logits"] == len(rows) * run["logits"]
            and proof["longest_build_seconds"] == max(m["build_seconds"] for m in proof["models"]),
            "Inconsistent totals")
    return CLAIMS


def check_numbers(text, pruning, proof):
    before, tail = text.split("## Results\n", 1)
    table, after = tail.split('## What "proved" means here', 1)
    require(table.strip() == result_text(pruning, proof), "README results differ from JSON")
    env = read(RESULTS / "phase0.json")["gates"]
    data = env["T0.3"]
    layers = read(RESULTS / "phase3.json")["layers"]
    bounds = read(RESULTS / "phase6.json")["gates"]["T6.7"]["python"]
    vectors = read(RESULTS / "phase5.json")["gates"]["T5.1"]["vectors"]
    fan = max(layer["fan_in"] for layer in layers.values())
    bits = (bounds["conv1"]["box"][1] + 1).bit_length()
    require(bits == 8 and env["T0.2"]["toolchain"].startswith("leanprover/lean4:")
            and len(data["modulations"]) == 11 and min(data["snrs_db"]) == -20
            and max(data["snrs_db"]) == 18 and 0 in data["snrs_db"]
            and PRUNE_TOLERANCE_PTS == 3 and data["valid"], "README dataset or contract")
    # Check every digit-bearing line outside the generated results, including
    # version strings and identifiers. Unrecognized numeric additions fail closed.
    expected = [*CLAIMS, '## Why the interesting result is not "INT32 is safe"',
                f"With INT{bits} x INT{bits} products and fan-in of at most {fan}, INT32 has a huge margin. "
                "The useful question is how narrow the accumulator can be made while still being provably safe, "
                "and how that width changes as the network is pruned. That is a chip-area question.",
                f"| Inputs to each dot product | First layer {bounds['conv1']['box']}, later layers {bounds['conv2']['box']} |",
                f"| Lean inference and Python weight export | Tested against the integer reference on {vectors} "
                "vectors per model. Export remains trusted. |",
                f"Use Windows PowerShell, Git, CPU Python {env['T0.1']['python']} and elan with the toolchain pinned "
                "in `lean/lean-toolchain`. From a fresh checkout, place the trusted DeepSig file "
                "`RML2016.10a_dict.pkl` in the repository root. Pickle can execute code. Obtain the dataset "
                "separately and follow its license.",
                f"Inspect `artifacts/int{bits}/smoke/report.json`. Smoke accuracy is excluded from model "
                "selection and published results."]
    require([line for line in (before + after).splitlines() if re.search(r"\d", line)] == expected,
            "Unmatched README number outside results")
    return len(re.findall(r"\d+(?:[.,]\d+)*", text))


def repository():
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")[:-1]
    sizes = {}
    for name in files:
        path = ROOT / name
        require(path.suffix.lower() not in {".pkl", ".pickle", ".npz", ".npy", ".pt", ".pth"}
                and not name.lower().startswith(("data/", "artifacts/")), f"Tracked data: {name}")
        sizes[name] = path.stat().st_size if path.exists() else 0
    index = subprocess.check_output(["git", "ls-files", "--format=%(objectsize)"], cwd=ROOT)
    largest = max(max(sizes.values()), max(map(int, index.splitlines())))
    require(largest <= 5_000_000, "Oversized tracked file")
    return {"tracked": len(files), "largest_bytes": largest, "datasets": 0}


def report(*, smoke=False):
    if smoke:
        return smoke_report()
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    pruning, proof = (read(RESULTS / f"phase{i}.json") for i in (7, 8))
    return {"numbers": check_numbers(text, pruning, proof),
            "claims": check_claims(text, pruning, proof), "repository": repository()}
