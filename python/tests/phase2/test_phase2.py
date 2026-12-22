"""Phase 2 gate against the full baseline artifacts, without retraining."""

import csv
import hashlib
import json

import numpy as np
import pytest
import torch
from torch import nn

from radioproof.config import SEED
from radioproof.data import MODULATIONS, PROCESSED, make_loaders
from radioproof.model import build_model
from radioproof.train import FLOAT, RESULTS, load_checkpoint

CHECKPOINT = FLOAT / "baseline.pt"


@pytest.fixture(scope="module")
def baseline():
    report = json.loads((RESULTS / "baseline.json").read_text(encoding="utf-8"))
    assert report["smoke"] is False
    assert report["seed"] == SEED == 1337
    assert report["device"] == "cpu"
    assert report["split_sha256"] == hashlib.sha256(
        (PROCESSED / "split.npz").read_bytes()
    ).hexdigest()
    return report


@pytest.fixture(scope="module")
def evidence(baseline):
    gates = {}
    yield gates
    if len(gates) == 6:
        report = {key: baseline[key] for key in (
            "seed", "python", "versions", "split_sha256", "checkpoint_sha256",
            "device", "threads", "epochs", "best_epoch", "batch_size",
        )}
        report["gates"] = gates
        (RESULTS / "phase2.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )


@pytest.fixture(scope="module")
def validation(baseline):
    """Recompute labels and predictions from the actual validation loader."""
    loader = make_loaders(baseline["batch_size"])["val"]
    model = load_checkpoint(CHECKPOINT)
    with torch.inference_mode():
        batches = [(model(x).argmax(1), y, db) for x, y, db in loader]
    pred, y, db = (torch.cat(col).numpy() for col in zip(*batches))
    assert len(pred) == 44000 and (db >= 0).sum() == 22000
    return pred, y, db


def test_t2_1_architecture(baseline, evidence):
    torch.manual_seed(SEED)
    model = build_model().eval()
    assert [type(layer) for layer in model] == (
        [nn.Conv1d, nn.BatchNorm1d, nn.ReLU, nn.MaxPool1d] * 3
        + [nn.Flatten, nn.Linear, nn.ReLU, nn.Linear]
    )
    x = torch.zeros(2, 2, 128)
    for i, (inputs, kernel) in enumerate(((2, 5), (32, 5), (32, 3))):
        block = model[4*i:4*i+4]
        conv, bn, _, pool = block
        assert (conv.in_channels, conv.out_channels) == (inputs, 32)
        assert conv.kernel_size == (kernel,) and conv.padding == (kernel // 2,)
        assert conv.stride == conv.dilation == (1,) and conv.groups == 1
        assert bn.num_features == 32 and pool.kernel_size == pool.stride == 2
        x = block(x)
        assert x.shape == (2, 32, 64 >> i)
    assert model[12].start_dim == 1 and model[12].end_dim == -1
    assert model[13].weight.shape == (32, 512)
    assert model[15].weight.shape == (11, 32)
    assert model[12:](x).shape == (2, 11)
    count = sum(p.numel() for p in model.parameters())
    assert count == baseline["parameters"] <= 40000
    evidence["T2.1"] = {"parameters": count}


def test_t2_2_budget(baseline, evidence):
    times = [row["seconds"] for row in baseline["history"]]
    assert len(times) == baseline["epochs"] > 0
    assert all(0 < t <= 600 for t in times)
    assert len(times) == min(24, int(1200 / times[0]))
    evidence["T2.2"] = {
        "first_seconds": times[0], "max_seconds": max(times), "total_seconds": sum(times)
    }


def test_t2_3_floors(validation, evidence):
    pred, y, db = validation
    correct = pred == y
    overall = float(correct.mean())
    high = float(correct[db == 18].mean())
    assert overall >= 0.40
    assert high >= 0.70
    evidence["T2.3"] = {"val_overall": overall, "val_18_db": high}


def test_t2_4_outputs(baseline, validation, evidence):
    assert hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest() == baseline["checkpoint_sha256"]
    pred, y, db = validation
    with (RESULTS / "baseline_per_snr.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [int(r["snr_db"]) for r in rows] == list(range(-20, 20, 2))
    for row in rows:
        key = row["snr_db"]
        mask = db == int(key)
        assert float(row["val_accuracy"]) == (pred[mask] == y[mask]).mean()
        assert float(row["test_accuracy"]) == baseline["test"]["per_snr"][key]
    with (RESULTS / "baseline_val_confusion_18.csv").open(encoding="utf-8") as f:
        header, *matrix = csv.reader(f)
    assert header[1:] == [row[0] for row in matrix] == MODULATIONS
    high = db == 18
    expected = np.bincount(11 * y[high] + pred[high], minlength=121).reshape(11, 11)
    np.testing.assert_array_equal(np.array([r[1:] for r in matrix], dtype=int), expected)
    assert expected.sum() == 2200
    evidence["T2.4"] = {"snr_rows": len(rows), "matrix_samples": int(expected.sum()),
                        "checkpoint_bytes": CHECKPOINT.stat().st_size}


def test_t2_5_metrics(baseline, validation, evidence):
    pred, y, db = validation
    correct = pred == y
    assert baseline["val_P0"] == correct[db >= 0].mean()
    assert baseline["val_overall"] == correct.mean()
    best = max(baseline["history"], key=lambda row: row["val_P"])
    assert baseline["best_epoch"] == best["epoch"]
    assert baseline["val_P0"] == best["val_P"]
    for name in ("val", "test"):
        split = baseline[name]
        assert split["samples"] == 44000 and split["P_samples"] == 22000
        by_snr = [split["per_snr"][str(s)] for s in range(-20, 20, 2)]
        assert all(0 <= acc <= 1 for acc in by_snr)
        # Every SNR has equal support in these stratified splits.
        assert split["overall"] == baseline[name + "_overall"] == pytest.approx(np.mean(by_snr))
        p = baseline["val_P0" if name == "val" else "test_P"]
        assert split["P"] == p == pytest.approx(np.mean(by_snr[10:]))
    evidence["T2.5"] = {k: baseline[k] for k in ("val_P0", "val_overall", "test_P", "test_overall")}


def test_t2_6_reload(validation, evidence):
    pred, _, _ = validation
    original = np.load(FLOAT / "baseline_val_predictions.npy", allow_pickle=False)
    np.testing.assert_array_equal(original, pred)
    evidence["T2.6"] = {"predictions": len(pred), "mismatches": int((original != pred).sum())}
