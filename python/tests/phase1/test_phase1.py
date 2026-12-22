"""Full Phase 1 gate, using independent builds outside the production directory."""

import hashlib
import json
import platform
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest

from radioproof.config import SEED
from radioproof.data import input_scale, make_loaders, prepare_data

ROOT = Path(__file__).resolve().parents[3]
SIZES = {"train": 132000, "val": 44000, "test": 44000}


@pytest.fixture(scope="module")
def scratch():
    parent = ROOT / "data" / "processed"
    parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=parent) as directory:
        yield Path(directory)


@pytest.fixture(scope="module")
def build(scratch):
    dest = scratch / "first"
    prepare_data(output_dir=dest)
    with np.load(dest / "rml2016a.npz", allow_pickle=False) as arrays:
        x, y, snr = (arrays[name] for name in ("X", "y", "snr"))
    with np.load(dest / "split.npz", allow_pickle=False) as archive:
        splits = dict(archive)
    return dest, x, y, snr, splits


@pytest.fixture(scope="module")
def evidence():
    gates = {}
    yield gates
    if len(gates) == 5:
        report = {
            "seed": SEED,
            "python": platform.python_version(),
            "versions": {p: version(p) for p in ("numpy", "torch", "matplotlib", "pytest")},
            "gates": gates,
        }
        (ROOT / "results" / "phase1.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )


def test_t1_1_arrays(build, evidence):
    _, x, y, snr, _ = build
    assert x.shape == (220000, 2, 128) and x.dtype == np.float32
    assert y.shape == snr.shape == (220000,)
    assert all(np.issubdtype(a.dtype, np.integer) for a in (y, snr))
    assert np.isfinite(x).all()
    evidence["T1.1"] = {
        "shape": x.shape, "dtype": str(x.dtype), "labels": len(y), "snrs": len(snr)
    }


def test_t1_2_stratification(build, evidence):
    _, _, y, snr, splits = build
    sizes = {k: len(v) for k, v in splits.items()}
    assert sizes == SIZES
    expected = {(label, db) for label in range(11) for db in range(-20, 20, 2)}
    counts = {}
    for name, target in zip(("train", "val", "test"), (600, 200, 200)):
        idx = splits[name]
        pairs = np.column_stack((y[idx], snr[idx]))
        keys, freq = np.unique(pairs, axis=0, return_counts=True)
        assert set(map(tuple, keys)) == expected
        assert np.all(freq == target)
        counts[name] = int(freq[0])
    evidence["T1.2"] = {"sizes": sizes, "keys": len(keys), "per_key": counts}


def test_t1_3_exact_coverage(build, evidence):
    splits = build[-1]
    for idx in splits.values():
        assert idx.ndim == 1 and np.issubdtype(idx.dtype, np.integer)
    # Equality to a permutation proves coverage and excludes all duplicates.
    indices = np.concatenate(list(splits.values()))
    np.testing.assert_array_equal(np.sort(indices), np.arange(220000))
    unique = len(np.unique(indices))
    evidence["T1.3"] = {"unique": unique, "duplicates": len(indices) - unique}


def test_t1_4_independent_builds(build, scratch, evidence):
    second = scratch / "second"
    prepare_data(output_dir=second)
    hashes = [
        hashlib.sha256((directory / "split.npz").read_bytes()).hexdigest()
        for directory in (build[0], second)
    ]
    assert hashes[0] == hashes[1]
    evidence["T1.4"] = {"sha256": hashes}


def test_t1_5_train_only(build, evidence):
    dest, x, _, _, splits = build
    scale = json.loads((dest / "scales.json").read_text(encoding="utf-8"))["s_in"]
    expected = float(np.percentile(np.abs(x[splits["train"]]), 99.9)) / 127
    assert scale == expected
    changed = x.copy()
    changed[splits["val"]] = 1e6
    changed[splits["test"]] = -1e6
    after = input_scale(changed, splits["train"])
    assert after == scale
    evidence["T1.5"] = {"s_in": scale, "reference": expected, "after_mutation": after}


def test_smoke_and_loaders(build):
    dest, x, y, snr, splits = build
    sizes = prepare_data(smoke=True, output_dir=dest)["sizes"]
    assert sizes == {k: n // 20 for k, n in SIZES.items()}
    loaders = make_loaders(64, smoke=True, output_dir=dest)
    with np.load(dest / "smoke" / "split.npz", allow_pickle=False) as smoke:
        for name, loader in loaders.items():
            assert loader.num_workers == 0 and len(loader.dataset) == sizes[name]
            original = splits[name].reshape(220, -1)
            selected = original[:, :original.shape[1] // 20].ravel()
            for tensor, full in zip(loader.dataset.dataset.tensors, (x, y, snr)):
                np.testing.assert_array_equal(tensor.numpy()[smoke[name]], full[selected])
            batch = next(iter(loader))
            assert batch[0].shape == (64, 2, 128)
            assert all(t.device.type == "cpu" for t in batch)
    with np.load(dest / "split.npz", allow_pickle=False) as full:
        for name in SIZES:
            np.testing.assert_array_equal(full[name], splits[name])
