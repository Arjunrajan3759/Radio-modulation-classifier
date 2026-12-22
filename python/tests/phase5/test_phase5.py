"""Run the compiled Lean executable and compare its JSON lines to Phase 4."""

import hashlib
import json
import platform
import subprocess
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pytest

from radioproof.config import SEED
from radioproof.export import INT8, baseline_source
from radioproof.intref import NAMES

ROOT = Path(__file__).resolve().parents[3]
LEAN = ROOT / "lean"
MODEL = INT8 / "baseline/model.json"
VECTORS = INT8 / "baseline/test_vectors.json"
SOURCE = LEAN / "RadioProof/Model/Baseline.lean"
EXE = LEAN / ".lake/build/bin/radioproof.exe"


def run(*args):
    start = perf_counter()
    result = subprocess.run(args, cwd=LEAN, encoding="utf-8", capture_output=True)
    elapsed = perf_counter() - start
    if result.returncode:
        pytest.fail(f"{args} failed ({result.returncode})\n{result.stderr}\n{result.stdout[-4000:]}")
    return result.stdout, result.stderr, elapsed


@pytest.fixture(scope="module")
def build():
    model = json.loads(MODEL.read_text(encoding="utf-8"))
    assert SOURCE.read_text(encoding="utf-8") == baseline_source(model)
    out, err, elapsed = run("lake", "build")
    log = (out + err).strip()
    assert EXE.is_file() and "sorry" not in log.lower(), log
    return {"seconds": elapsed, "output": log}


@pytest.fixture(scope="module")
def evidence(build):
    gates = {}
    yield gates
    if len(gates) == 4:
        report = {
            "seed": SEED,
            "python": platform.python_version(),
            "lean": run("lean", "--version")[0].strip(),
            "versions": {p: version(p) for p in ("numpy", "torch", "matplotlib", "pytest")},
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in (MODEL, VECTORS, SOURCE)},
            "gates": gates,
        }
        (ROOT / "results/phase5.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )


@pytest.fixture(scope="module")
def vectors():
    return json.loads(VECTORS.read_text(encoding="utf-8"))


def predict(*options):
    out, err, elapsed = run(EXE, VECTORS, *options)
    assert not err, err
    rows = [json.loads(line) for line in out.splitlines()]
    assert len(rows) == 1000
    logits = np.asarray([row["logits"] for row in rows])
    assert logits.shape == (1000, 11) and logits.dtype.kind == "i"
    return rows, logits, elapsed


@pytest.fixture(scope="module")
def baseline(build):
    return predict()


def test_t5_1_logits_and_argmax(vectors, baseline, evidence):
    rows, logits, seconds = baseline
    predicted = np.asarray([row["argmax"] for row in rows])
    assert predicted.shape == (1000,) and predicted.dtype.kind == "i"
    np.testing.assert_array_equal(logits, vectors["logits"])
    np.testing.assert_array_equal(predicted, vectors["argmax"])
    np.testing.assert_array_equal(predicted, logits.argmax(axis=1))
    evidence["T5.1"] = {
        "vectors": len(rows), "logits": logits.size, "seconds": seconds,
        "logit_mismatches": int(np.count_nonzero(logits != vectors["logits"])),
        "argmax_mismatches": int(np.count_nonzero(predicted != vectors["argmax"])),
    }


def test_t5_2_activations(vectors, baseline, evidence):
    rows, _, _ = baseline
    expected = vectors["activations_first50"]
    assert set(expected) == set(NAMES)
    assert all(set(r["activations"]) == set(NAMES) for r in rows[:50])
    sizes = {}
    for name, shape in zip(NAMES, [(32, 64), (32, 32), (32, 16), (32,), (11,)], strict=True):
        actual = np.asarray([row["activations"][name] for row in rows[:50]])
        assert actual.shape == (50, *shape) and actual.dtype.kind == "i"
        np.testing.assert_array_equal(actual, expected[name])
        sizes[name] = actual.size
    evidence["T5.2"] = {"vectors": 50, "elements": sizes, "total": sum(sizes.values())}


def test_t5_3_mutation(baseline, evidence):
    rows, logits, _ = baseline
    mutant, changed, seconds = predict("--mutate")
    diff = changed - logits
    affected = int(np.count_nonzero(diff[:, 0]))
    assert affected > 0
    assert not diff[:, 1:].any()
    # Increasing dense2[0,3] by one adds exactly hidden activation 3 to logit 0.
    for i, row in enumerate(rows[:50]):
        assert mutant[i]["activations"]["dense1"] == row["activations"]["dense1"]
        assert diff[i, 0] == row["activations"]["dense1"][3]
    weight = json.loads(MODEL.read_text(encoding="utf-8"))["layers"][-1]["w"][0][3]
    assert weight + 1 <= 127
    evidence["T5.3"] = {
        "weight": "dense2[0,3]", "before": weight, "after": weight + 1,
        "vectors_changed": affected, "logits_changed": int(np.count_nonzero(diff)),
        "seconds": seconds,
    }


def test_t5_4_clean_build(build, evidence):
    assert "error:" not in build["output"].lower()
    evidence["T5.4"] = build
