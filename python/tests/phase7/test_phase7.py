"""Phase 7 checks on the saved trajectory. Do not repeat held-out evaluation."""

import csv
import inspect
import json
import math

import numpy as np
import pytest
import torch

from radioproof import prune
from radioproof.data import PROCESSED, make_loaders
from radioproof.model import rebuild_model
from radioproof.train import FLOAT, RESULTS, evaluate, load_checkpoint


@pytest.fixture(scope="module")
def report():
    data = json.loads((RESULTS / "phase7.json").read_text(encoding="utf-8"))
    base = json.loads((RESULTS / "baseline.json").read_text(encoding="utf-8"))
    assert not data["smoke"] and data["seed"] == 1337
    assert data["val_P0"] == base["val_P0"]
    assert data["steps"][0]["checkpoint_sha256"] == base["checkpoint_sha256"]
    assert data["split_sha256"] == prune.digest(PROCESSED / "split.npz")
    return data


@pytest.fixture(scope="module")
def validation():
    torch.manual_seed(1337)
    torch.use_deterministic_algorithms(True)
    return make_loaders(256)["val"]


def test_t7_1_masked_equivalence(report, validation):
    dataset = validation.dataset
    indices = np.random.default_rng(1337).choice(dataset.indices, 1024, replace=False)
    probe = dataset.dataset.tensors[0][indices]
    steps = report["steps"]
    for parent, row in zip(steps, steps[1:]):
        model = load_checkpoint(FLOAT / parent["checkpoint"])
        keep = prune.retained_indices(model)
        for i, actual in zip((0, 4, 8, 13), keep, strict=True):
            weights = model[i].weight.detach()
            n = len(weights)
            scores = weights.abs().flatten(1).sum(1).tolist()
            drop = min(n - 4, math.ceil(n / 10))
            ranked = sorted(range(n), key=scores.__getitem__)
            assert actual.tolist() == sorted(ranked[drop:])
        assert [idx.tolist() for idx in keep] == row["kept"]
        rebuilt = rebuild_model(model, keep)
        assert torch.equal(rebuilt[15].weight, model[15].weight[:, keep[-1]])
        assert torch.equal(rebuilt[15].bias, model[15].bias)
        assert prune.rebuild_error(model, rebuilt, keep, probe) <= 1e-5
        assert 0 <= row["max_abs_diff"] <= 1e-5


def test_t7_2_log_and_validation_replay(report, validation):
    with (RESULTS / "pruning.csv").open(encoding="utf-8") as f:
        table = list(csv.DictReader(f))
    assert len(table) == len(report["steps"]) > 1
    for i, (row, saved) in enumerate(zip(report["steps"], table, strict=True)):
        assert i == row["step"] == int(saved["step"])
        assert row["channels"] == json.loads(saved["channels"])
        assert row["checkpoint"] == saved["checkpoint"]
        path = FLOAT / row["checkpoint"]
        assert prune.digest(path) == row["checkpoint_sha256"]
        model = load_checkpoint(path)
        a, b, c, d = row["channels"]
        expected_macs = 128*10*a + 64*5*a*b + 32*3*b*c + 16*c*d + d*11
        assert row["macs"] == int(saved["macs"]) == expected_macs
        assert row["params"] == int(saved["params"]) == sum(p.numel() for p in model.parameters())
        metrics, _, _ = evaluate(model, validation)
        for key in ("P", "overall"):
            assert row["val_" + key] == float(saved["val_" + key]) == metrics[key]


def test_t7_3_threshold_and_retry(report):
    steps = report["steps"]
    floor = report["val_P0"] - 0.03
    assert report["threshold"] == floor
    assert prune.accepted(floor, report["val_P0"])
    assert not prune.accepted(math.nextafter(floor, -math.inf), report["val_P0"])
    for row in steps[1:]:
        attempts = row["attempts"]
        expected = [3, 10] if attempts[0]["val_P"] < floor else [3]
        assert [a["epochs"] for a in attempts] == expected
        for attempt in attempts:
            assert attempt["accepted"] == (attempt["val_P"] >= floor)
            assert 0 <= attempt["val_overall"] <= 1
        for key in ("accepted", "val_P", "val_overall"):
            assert row[key] == attempts[-1][key]
    assert all(s["accepted"] for s in steps[:-1])
    assert not steps[-1]["accepted"] or steps[-1]["channels"] == [4]*4
    chosen = max(s["step"] for s in steps if s["val_P"] >= floor)
    assert chosen == report["selected_step"]
    assert [r["step"] for r in steps if r["selected"]] == [chosen]


def test_t7_4_physical_shrink(report):
    steps = report["steps"]
    assert steps[0]["channels"] == [32]*4
    for prev, row in zip(steps, steps[1:]):
        assert prev["params"] > row["params"] and prev["macs"] > row["macs"]
        dims = [max(4, n - math.ceil(n / 10)) for n in prev["channels"]]
        assert row["channels"] == dims
        model = load_checkpoint(FLOAT / row["checkpoint"])
        assert [len(model[i].weight) for i in (0, 4, 8, 13)] == dims
        assert model[13].in_features == 16 * dims[2]
        assert model[15].weight.shape == (11, dims[3])
        assert not any("mask" in key for key in model.state_dict())


def test_t7_5_selection_is_validation_only(monkeypatch, report, tmp_path):
    assert list(inspect.signature(prune.select_step).parameters) == ["val_scores", "p0"]
    assert "test" not in inspect.signature(prune.trajectory).parameters
    p0 = report["val_P0"]
    assert prune.select_step([p0, p0 - .01, p0 - .02, p0 - .04], p0) == 2
    # Exercise the real selection and reporting order with sentinels, no test data.
    events = []
    select = prune.select_step

    def checked(scores, reference):
        assert all(type(v) is float for v in scores)
        assert not events
        events.append("selection")
        return select(scores, reference)

    def fake_metrics(model, loader):
        if loader is held_out:
            assert events and events[0] == "selection"
            events.append("test")
        else:
            assert loader is val and not events
        return {"P": p0, "overall": 0.5, "samples": 1, "P_samples": 1}, None, None

    held_out = object()
    loaders = make_loaders(256, smoke=True)
    val = loaders["val"]
    model = load_checkpoint(FLOAT / "baseline.pt")
    prune.save_checkpoint(model, tmp_path / "baseline.pt")
    monkeypatch.setattr(prune, "select_step", checked)
    monkeypatch.setattr(prune, "evaluate", fake_metrics)
    monkeypatch.setattr(prune, "fine_tune", lambda *_: 0)
    rows, selected = prune.trajectory(model, loaders["train"], val, p0, tmp_path, smoke=True)
    assert events == ["selection"]
    prune.report_test(rows, selected, held_out, tmp_path)
    assert events == ["selection", "test", "test"]


def test_t7_6_reporting_once_per_step(report, monkeypatch):
    baseline = json.loads((RESULTS / "baseline.json").read_text())
    steps = report["steps"]
    for key in ("test_P", "test_overall"):
        assert steps[0][key] == baseline[key]
    with (RESULTS / "pruning.csv").open(encoding="utf-8") as stream:
        for row, saved in zip(steps, csv.DictReader(stream), strict=True):
            assert row["test_samples"] == 44000 and row["test_P_samples"] == 22000
            for key in ("test_P", "test_overall"):
                assert 0 <= row[key] == float(saved[key]) <= 1
    calls = []
    sentinel = object()

    def count(model, loader):
        assert loader is sentinel
        calls.append(prune.dimensions(model)["channels"])
        return {"P": 0, "overall": 0, "samples": 1, "P_samples": 1}, None, None

    monkeypatch.setattr(prune, "evaluate", count)
    prune.report_test([r.copy() for r in steps], report["selected_step"], sentinel, FLOAT)
    assert calls == [row["channels"] for row in steps]


def test_retry_restarts_weights_and_shuffle(monkeypatch, tmp_path):
    loaders = make_loaders(256, smoke=True)
    parent = load_checkpoint(FLOAT / "baseline.pt")
    prune.save_checkpoint(parent, tmp_path / "baseline.pt")
    starts = []
    scores = iter([0.8, 0.76, 0.765])

    def attempt(model, loader, epochs):
        starts.append((epochs, model[0].weight.detach().clone(), loader.generator.get_state()))
        with torch.no_grad():
            model[0].weight.add_(1)
        torch.rand(1, generator=loader.generator)
        return 0

    def metrics(model, loader):
        assert loader is loaders["val"]
        return {"P": next(scores), "overall": 0.5}, None, None

    monkeypatch.setattr(prune, "fine_tune", attempt)
    monkeypatch.setattr(prune, "evaluate", metrics)
    rows, selected = prune.trajectory(parent, loaders["train"], loaders["val"], 0.8, tmp_path)
    assert [s[0] for s in starts] == [3, 10]
    assert torch.equal(starts[0][1], starts[1][1])
    assert torch.equal(starts[0][2], starts[1][2])
    assert selected == 0 and len(rows) == 2 and not rows[1]["accepted"]
