"""Phase 6 gate. Always build a fresh copy so no previous proof cache is trusted."""

import hashlib
import json
import platform
import re
import shutil
import subprocess
from importlib.metadata import version
from tempfile import TemporaryDirectory
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from radioproof.bounds import (
    MODEL, NAMES, PROOFS, ROOT, compute_bounds, proof_source, tamper, witness,
)
from radioproof.config import SEED
from radioproof.export import baseline_source
from radioproof.intref import accumulate, forward

LEAN = ROOT / "lean"
SOURCE = LEAN / "RadioProof/Model/Baseline.lean"
RESULTS = ROOT / "results"
NS = "RadioProof.Baseline."
GENERIC = ["term_mem_range", "prefix_sum_mem_range", "prefix_enclosed",
           "check_sound", "layer_sound", "interval_sound", "requant_sound"]


@pytest.fixture(scope="module")
def model():
    data = json.loads(MODEL.read_text(encoding="utf-8"))
    previous = json.loads((RESULTS / "phase5.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == previous["sha256"]["model.json"]
    assert SOURCE.read_text(encoding="utf-8") == baseline_source(data)
    assert PROOFS.read_text(encoding="utf-8") == proof_source(data)
    return data


@pytest.fixture(scope="module")
def build(model):
    with TemporaryDirectory() as scratch:
        directory = Path(scratch) / "lean"
        shutil.copytree(LEAN, directory, ignore=shutil.ignore_patterns(".lake", "build"))
        start = perf_counter()
        result = subprocess.run(["lake", "build"], cwd=directory, timeout=900,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, encoding="utf-8")
        elapsed = perf_counter() - start
    assert result.returncode == 0, result.stdout
    assert "Built RadioProof.Proofs.Baseline" in result.stdout, result.stdout
    return elapsed, result.stdout


@pytest.fixture(scope="module")
def audits(build):
    records = {}
    pattern = r"'(RadioProof[.\w]+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]*)\])"
    for name, deps in re.findall(pattern, build[1]):
        records[name] = [v.strip() for v in deps.split(",") if v.strip()]
    return records


@pytest.fixture(scope="module")
def evidence():
    gates = {}
    yield gates
    if len(gates) == 9:
        report = {
            "seed": SEED, "python": platform.python_version(),
            "lean": subprocess.check_output(["lean", "--version"], cwd=LEAN, text=True).strip(),
            "versions": {p: version(p) for p in ("numpy", "torch", "matplotlib", "pytest")},
            "sha256": {str(p.relative_to(ROOT).as_posix()): hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (MODEL, SOURCE, PROOFS, LEAN / "RadioProof/Bounds.lean",
                                 LEAN / "RadioProof/Check.lean")},
            "gates": gates,
        }
        (RESULTS / "phase6.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def test_t6_1_clean_build(build, evidence):
    seconds, output = build
    assert 0 < seconds < 900
    assert "error:" not in output and "sorry" not in output
    evidence["T6.1"] = {"seconds": seconds, "output": output}


def test_t6_2_generic_theorems(audits, evidence):
    names = ["RadioProof." + name for name in GENERIC]
    assert set(names) <= audits.keys()
    evidence["T6.2"] = names


def test_t6_3_all_prefixes(audits, evidence):
    names = [f"{NS}layer{i}_{kind}" for i in range(1, 6)
             for kind in ("certificate", "int32_safe", "width_safe", "interval")]
    assert set(names) <= audits.keys()
    evidence["T6.3"] = names


def test_t6_4_requant(audits, model, evidence):
    intervals = compute_bounds(model)
    products = {}
    for i, name in enumerate(NAMES[:-1], 1):
        theorem = f"{NS}layer{i}_requant_int64_safe"
        assert theorem in audits
        row = intervals[name]
        m = row["multiplier"]
        low, high = row["lo"] * m, row["hi"] * m
        assert 0 < m < 2**31 and -(2**63) <= low <= high < 2**63
        products[name] = {"theorem": theorem, "lo": low, "hi": high, "M": m}
    evidence["T6.4"] = products


def test_t6_5_axioms(audits, evidence):
    source = PROOFS.read_text(encoding="utf-8")
    declared = re.findall(r"^theorem (\w+)", source, re.M)
    expected = {NS + n for n in declared} | {"RadioProof." + n for n in GENERIC}
    assert set(audits) == expected
    for name, deps in audits.items():
        assert set(deps) <= {"propext", "Classical.choice", "Quot.sound"}, (name, deps)
    evidence["T6.5"] = {"count": len(audits), "dependencies": audits}


def test_t6_6_source_scan(evidence):
    files = [path for path in LEAN.rglob("*.lean") if ".lake" not in path.parts]
    assert PROOFS in files and SOURCE in files
    forbidden = re.compile(r"\b(sorry|axiom|native_decide|admit)\b")
    for path in files:
        assert not forbidden.search(path.read_text(encoding="utf-8")), path
    evidence["T6.6"] = sorted(p.relative_to(LEAN).as_posix() for p in files)


def test_t6_7_independent_widths(model, build, evidence):
    widths = {name: int(bits) for name, bits in re.findall(r"WIDTH (\w+) (\d+)", build[1])}
    bounds = compute_bounds(model)
    assert widths == {k: v["bits"] for k, v in bounds.items()}
    assert set(widths) == set(NAMES)
    observations = json.loads((RESULTS / "phase4.json").read_text())["layers"]
    for name, bound in bounds.items():
        observed = observations[name]["max_abs_prefix"]
        assert observed <= max(-bound["lo"], bound["hi"])
        bound["observed_abs_prefix"] = observed
    evidence["T6.7"] = {"lean": widths, "python": bounds}


def test_t6_8_tight_witness(model, audits, evidence):
    assert NS + "layer1_witness" in audits
    bounds = compute_bounds(model)
    case = witness(model, bounds)
    layer = model["layers"][0]
    signal = np.zeros((1, 2, 128), dtype=np.int8)
    signal[0, :, :layer["k"]] = np.array(case["window"]).reshape(2, layer["k"])
    _, observed = forward(model["layers"], signal)
    weights = np.asarray(layer["w"]).reshape(32, -1)
    bias = np.asarray(layer["b"])
    # Recover the signed pre-ReLU result at the first interior convolution window.
    window = signal[0, :, :layer["k"]].reshape(1, -1)
    result, _ = accumulate(window, weights, bias, False)
    reached = int(result[0, case["channel"]])
    assert reached == case["target"]
    assert abs(reached) == observed["conv1"]["max_abs_prefix"]
    assert abs(reached) == max(abs(bounds["conv1"]["lo"]), abs(bounds["conv1"]["hi"]))
    bits = case["bits"] - 1
    half = 1 << (bits - 1)
    wrapped = exact = int(bias[case["channel"]])
    first_overflow = None
    for k, (w, x) in enumerate(zip(weights[case["channel"]], window[0], strict=True), 1):
        term = int(w) * int(x)
        exact += term
        wrapped = (wrapped + term + half) % (2 * half) - half
        if wrapped != exact and first_overflow is None:
            first_overflow = k
    assert first_overflow is not None and exact == reached and wrapped != exact
    evidence["T6.8"] = {**case, "narrow_bits": bits, "wrapped": wrapped,
                        "first_overflow": first_overflow, "reached": reached}


def test_t6_9_single_weight(model, audits, evidence):
    assert NS + "layer3_tamper_rejected" in audits
    bounds = compute_bounds(model)
    case = tamper(model, bounds)
    layer = model["layers"][2]
    original = np.asarray(layer["w"])
    changed = original.copy()
    changed[case["channel"]].flat[case["index"]] = case["after"]
    assert np.count_nonzero(changed != original) == 1 and case["after"] > case["before"]
    damaged = {**model, "layers": list(model["layers"])}
    damaged["layers"][2] = {**layer, "w": changed.tolist()}
    after = compute_bounds(damaged)["conv3"]
    assert bounds["conv3"]["bits"] == case["bits"] < after["bits"]
    evidence["T6.9"] = {**case, "damaged_width": after["bits"], "damaged_high": after["hi"]}


def test_export_unchanged_after_mutation(model):
    previous = json.loads((RESULTS / "phase5.json").read_text())["sha256"]
    assert model == json.loads(MODEL.read_text(encoding="utf-8"))
    assert hashlib.sha256(MODEL.read_bytes()).hexdigest() == previous["model.json"]
    assert SOURCE.read_text(encoding="utf-8") == baseline_source(model)
