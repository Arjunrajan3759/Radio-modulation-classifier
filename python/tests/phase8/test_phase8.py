"""Check every trajectory point against its frozen inputs and fresh Lean build evidence."""

import csv
import json
import re

import numpy as np
import pytest
import torch
from matplotlib.image import imread

from radioproof.bounds import NAMES, compute_bounds, signed_width
from radioproof.data import MODULATIONS, PROCESSED, make_loaders
from radioproof.export import sample
from radioproof.intref import forward
from radioproof.quant import fold_bn, multiplier, quantize_input
from radioproof.train import FLOAT, ROOT, RESULTS, load_checkpoint
from radioproof.trajectory import LEAN, audit, digest, location, read, sources, table_row


@pytest.fixture(scope="module")
def trajectory():
    pruning = read(RESULTS / "phase7.json")
    report = read(RESULTS / "phase8.json")
    assert report["selected_step"] == pruning["selected_step"]
    assert report["model_count"] == len(pruning["steps"]) == len(report["models"])
    assert pruning["split_sha256"] == digest(PROCESSED / "split.npz")
    return list(zip(pruning["steps"], report["models"], strict=True))


@pytest.fixture(scope="module")
def samples():
    loaders = make_loaders(256)
    return sample(loaders["val"], 1000).double(), sample(loaders["test"], 1000).numpy()


@torch.inference_mode()
def check_ptq(row, val, samples, model, vectors):
    x, test = samples
    checkpoint = FLOAT / row["checkpoint"]
    assert digest(checkpoint) == row["checkpoint_sha256"] == val["checkpoint_sha256"]
    assert val["split_sha256"] == digest(PROCESSED / "split.npz")
    assert val["seed"] == 1337 and not val["smoke"]
    original = load_checkpoint(checkpoint).double()
    folded = fold_bn(original)
    assert not any(isinstance(layer, torch.nn.BatchNorm1d) for layer in folded)
    assert val["fold_samples"] == len(x) == 1000
    assert (original(x) - folded(x)).abs().max().item() <= 1e-4
    assert val["fold_max_abs"] <= 1e-4
    layers = model["layers"]
    scale = read(PROCESSED / "scales.json")["s_in"]
    assert model["name"] == location(row)[0].name
    assert model["input"] == dict(channels=2, length=128, scale=scale, lo=-128, hi=127)
    assert model["meta"] == dict(classes=MODULATIONS, versions=val["versions"],
                                 val_P=val["int8_val"]["P"], split_seed=1337)
    a, b, c, d = row["channels"]
    shapes = [(a, 2, 5), (b, a, 5), (c, b, 3), (d, 16*c), (11, d)]
    for i, (name, layer, shape) in enumerate(zip(NAMES, layers, shapes, strict=True)):
        w, bias = np.asarray(layer["w"]), np.asarray(layer["b"])
        assert w.dtype.kind == bias.dtype.kind == "i"
        assert w.shape == shape and bias.shape == shape[:1]
        assert -127 <= w.min() <= w.max() <= 127
        assert -2**31 <= bias.min() <= bias.max() < 2**31
        if i < 4:
            q = layer["requant"]
            assert 0 < q["M"] < 2**31 and 8 <= q["sh"] <= 40
            assert q == multiplier(val["layers"][name]["bias"] / val["hidden_scales"][i])
        else:
            assert "requant" not in layer
    # Source regeneration also validates the JSON layer attributes and tensor dimensions.
    inputs = np.asarray(vectors["inputs"])
    assert inputs.shape == (1000, 2, 128)
    np.testing.assert_array_equal(inputs, quantize_input(test, scale))
    with pytest.raises(TypeError):
        forward(layers, inputs[:1].astype(np.float32))
    for key in ("b", "w"):
        bad = {**layers[0], key: np.asarray(layers[0][key], dtype=np.float64)}
        with pytest.raises(TypeError):
            forward([bad, *layers[1:]], inputs[:1])
    metrics = val["int8_val"]
    assert metrics["samples"] == 44000 and metrics["P_samples"] == 22000
    assert metrics["P"] == metrics["P_correct"] / 22000
    assert metrics["overall"] == metrics["correct"] / 44000
    assert val["float_val"] == {"P": row["val_P"], "overall": row["val_overall"]}
    assert abs(metrics["P"] - row["val_P"]) * 100 <= 1.0
    assert abs(metrics["overall"] - row["val_overall"]) * 100 <= 1.5
    assert val["T4_4"] and metrics == val["wrapped_val"]
    assert val["mismatches"] == dict.fromkeys(NAMES, 0)
    assert val["vectors"] == 1000 and val["activation_vectors"] == 50
    outputs, _ = forward(layers, inputs)
    for name, values in outputs.items():
        if name != "dense2":
            assert values.dtype == np.int8 and 0 <= values.min() <= values.max() <= 127
        np.testing.assert_array_equal(values[:50], vectors["activations_first50"][name])
    logits = outputs["dense2"]
    assert logits.shape == (1000, 11) and logits.dtype == np.int32
    np.testing.assert_array_equal(logits, vectors["logits"])
    np.testing.assert_array_equal(logits.argmax(axis=1), vectors["argmax"])


def test_t8_1_per_model(trajectory, samples):
    for path in LEAN.rglob("*.lean"):
        if ".lake" not in path.parts:
            assert not re.search(r"\b(sorry|axiom|native_decide|admit)\b", path.read_text(encoding="utf-8"))
    for row, result in trajectory:
        folder, module = location(row)
        assert row["step"] == result["step"]
        for relative, sha in result["sha256"].items():
            assert digest(ROOT / relative) == sha
        for path, source in sources(row).items():
            assert path.read_text(encoding="utf-8") == source
        model = read(folder / "model.json")
        check_ptq(row, result["validation"], samples, model, read(folder / "test_vectors.json"))
        assert result["vectors"] == 1000 and result["logits"] == 11000
        assert result["logit_mismatches"] == result["argmax_mismatches"] == 0
        log = result["build_log"]
        assert 0 < result["build_seconds"] < 900
        assert f"Built RadioProof.Proofs.{module}" in log and "Build completed successfully" in log
        assert "sorry" not in log and "error:" not in log
        assert audit(log, module) == result["audits"]
        widths = {n: int(w) for n, w in re.findall(r"WIDTH (\w+) (\d+)", log)}
        assert widths == result["lean_widths"] == {n: v["bits"] for n, v in compute_bounds(model).items()}


def test_t8_2_table(trajectory):
    with (RESULTS / "trajectory.csv").open(encoding="utf-8") as f:
        data = list(csv.DictReader(f))
    for saved, (row, result) in zip(data, trajectory, strict=True):
        assert saved == {k: str(v) for k, v in table_row(row, result).items()}
        assert json.loads(saved["channels"]) == row["channels"]
        for name in NAMES:
            assert int(saved[f"{name}_proven_bits"]) == result["lean_widths"][name]
            assert int(saved[f"{name}_observed_bits"]) == result["bounds"][name]["observed_bits"]


def test_t8_3_prefix_soundness(trajectory):
    for row, result in trajectory:
        model = read(location(row)[0] / "model.json")
        for name, interval in compute_bounds(model).items():
            stats = result["validation"]["layers"][name]
            lo, hi = stats["min_prefix"], stats["max_prefix"]
            assert 0 < stats["max_abs_acc"] <= stats["max_abs_prefix"] == max(abs(lo), abs(hi))
            assert interval["lo"] <= lo <= hi <= interval["hi"]
            bits = result["bounds"][name]["observed_bits"]
            assert bits == signed_width(lo, hi) <= interval["bits"] <= 32


def test_t8_4_plots():
    for name in ("params_vs_val_p.png", "proven_width_vs_channels.png", "observed_vs_proven.png"):
        image = imread(RESULTS / name)
        assert image.shape[0] >= 600 and image.shape[1] >= 1000 and image.std() > 0
