"""Phase 4 checks against the measured baseline run and exported artifacts."""

import hashlib
import json

import numpy as np
import pytest
import torch

from radioproof.data import MODULATIONS, PROCESSED, make_loaders
from radioproof.export import INT8, sample
from radioproof.intref import NAMES, accumulate, forward, requant
from radioproof.quant import fold_bn, multiplier, quantize_input
from radioproof.train import FLOAT, RESULTS, load_checkpoint


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def report():
    data = read(RESULTS / "phase4.json")
    assert not data["smoke"] and data["seed"] == 1337
    assert data["checkpoint_sha256"] == hashlib.sha256((FLOAT / "baseline.pt").read_bytes()).hexdigest()
    assert data["split_sha256"] == hashlib.sha256((PROCESSED / "split.npz").read_bytes()).hexdigest()
    return data


@pytest.fixture(scope="module")
def model():
    return read(INT8 / "baseline/model.json")


@pytest.fixture(scope="module")
def vectors():
    return read(INT8 / "baseline/test_vectors.json")


@torch.inference_mode()
def test_t4_1_fold(report):
    original = load_checkpoint(FLOAT / "baseline.pt").double()
    folded = fold_bn(original)
    assert not any(isinstance(layer, torch.nn.BatchNorm1d) for layer in folded)
    x = sample(make_loaders(256)["val"], 1000).double()
    assert report["fold_samples"] == len(x) == 1000
    assert (original(x) - folded(x)).abs().max().item() <= 1e-4
    assert report["fold_max_abs"] <= 1e-4


def test_t4_2_ranges(report, model, vectors):
    for i, (name, layer) in enumerate(zip(NAMES, model["layers"])):
        w, b = np.asarray(layer["w"]), np.asarray(layer["b"])
        assert w.dtype.kind == b.dtype.kind == "i"
        assert -127 <= w.min() <= w.max() <= 127
        assert -(2**31) <= b.min() <= b.max() < 2**31
        if i == 4:
            assert "requant" not in layer
            continue
        params = layer["requant"]
        assert 0 < params["M"] < 2**31 and 8 <= params["sh"] <= 40
        assert params == multiplier(report["layers"][name]["bias"] / report["hidden_scales"][i])
        y = np.asarray(vectors["activations_first50"][name])
        assert y.dtype.kind == "i" and 0 <= y.min() <= y.max() <= 127


def test_t4_3_integer_reference(model, vectors):
    x = np.array(vectors["inputs"][:2], dtype=np.int8)
    layers = model["layers"]
    activations, _ = forward(layers, x)
    assert all(v.dtype == np.int8 for v in list(activations.values())[:-1])
    assert activations["dense2"].dtype == np.int32
    with pytest.raises(TypeError):
        forward(layers, x.astype(np.float32))
    for field in ("w", "b"):
        bad = {**layers[0], field: np.asarray(layers[0][field], dtype=np.float64)}
        with pytest.raises(TypeError):
            forward([bad, *layers[1:]], x)
    with pytest.raises(TypeError):
        requant(np.array([1.0]), 1, 8)
    acc = np.array([-257, -128, 127, 128, 384, 2**30], dtype=np.int64)
    np.testing.assert_array_equal(requant(acc, 1, 8), [0, 0, 0, 1, 2, 127])


def test_scalar_integer_oracle(model, vectors):
    """Check one complete vector independently with Python integer operations."""
    x = vectors["inputs"][0]
    outputs, observed = forward(model["layers"], np.array([x], dtype=np.int8))
    for name, layer in zip(NAMES, model["layers"]):
        peak = final = 0

        def dot(weights, values, bias):
            nonlocal peak, final
            acc = bias
            peak = max(peak, abs(acc))
            for weight, value in zip(weights, values, strict=True):
                acc += weight * value
                peak = max(peak, abs(acc))
            final = max(final, abs(acc))
            if "requant" not in layer:
                return acc
            m = layer["requant"]["M"]
            sh = layer["requant"]["sh"]
            return min(127, max(0, (acc * m + 2**(sh - 1)) // 2**sh))

        if layer["type"] == "conv1d":
            pad = layer["pad"]
            padded = [[0] * pad + row + [0] * pad for row in x]
            windows = [
                [v for row in padded for v in row[t:t + layer["k"]]]
                for t in range(len(x[0]))
            ]
            pooled = []
            for kernel, bias in zip(layer["w"], layer["b"], strict=True):
                w = [v for channel in kernel for v in channel]
                values = [dot(w, window, bias) for window in windows]
                pooled.append([max(pair) for pair in zip(values[::2], values[1::2])])
            x = pooled
        else:
            if name == "dense1":
                x = [v for channel in x for v in channel]
            x = [dot(w, x, b) for w, b in zip(layer["w"], layer["b"], strict=True)]
        np.testing.assert_array_equal(outputs[name][0], x)
        assert observed[name] == {"max_abs_acc": final, "max_abs_prefix": peak}


def test_t4_4_ptq(report):
    baseline = read(RESULTS / "baseline.json")
    m = report["int8_val"]
    assert m["samples"] == 44000 and m["P_samples"] == 22000
    assert m["P"] == m["P_correct"] / 22000
    assert m["overall"] == m["correct"] / 44000
    assert abs(m["P"] - baseline["val_P0"]) * 100 <= 1.0
    assert abs(m["overall"] - baseline["val_overall"]) * 100 <= 1.5
    assert report["T4_4"]


def test_t4_5_wrapping(report):
    assert report["int8_val"] == report["wrapped_val"]
    assert report["mismatches"] == dict.fromkeys(NAMES, 0)
    for name in NAMES:
        info = report["layers"][name]
        assert 0 < info["max_abs_acc"] <= info["max_abs_prefix"] < 2**31
    # The first addition overflows, even though the second cancels it.
    args = (np.array([[1, 1]]), np.array([[1, -1]]), np.array([2**31 - 1]))
    for wrap in (False, True):
        result, peak = accumulate(*args, wrap)
        assert peak == 2**31 and result.item() == 2**31 - 1
    args = (np.array([[1]]), np.array([[1]]), np.array([2**31 - 1]))
    assert accumulate(*args, False)[0].item() == 2**31
    assert accumulate(*args, True)[0].item() == -(2**31)


def test_t4_6_export(report, model, vectors):
    scale = read(PROCESSED / "scales.json")["s_in"]
    assert model["name"] == "baseline"
    assert model["input"] == dict(channels=2, length=128, scale=scale, lo=-128, hi=127)
    assert model["meta"] == {"classes": MODULATIONS, "versions": report["versions"],
                             "split_seed": 1337, "val_P": report["int8_val"]["P"]}
    shapes = [(32, 2, 5), (32, 32, 5), (32, 32, 3), (32, 512), (11, 32)]
    assert len(model["layers"]) == len(shapes)
    for layer, shape in zip(model["layers"], shapes):
        assert np.shape(layer["w"]) == shape and np.shape(layer["b"]) == shape[:1]
        if len(shape) == 3:
            assert layer["type"] == "conv1d"
            assert (layer["out_ch"], layer["in_ch"], layer["k"]) == shape
            assert layer["pool"] == 2 and layer["pad"] == shape[2] // 2
        else:
            assert layer["type"] == "dense" and (layer["out"], layer["in"]) == shape
    inputs = np.asarray(vectors["inputs"])
    assert inputs.shape == (1000, 2, 128)
    test = sample(make_loaders(256)["test"], 1000).numpy()
    np.testing.assert_array_equal(inputs, quantize_input(test, scale))
    outputs, _ = forward(model["layers"], inputs)
    logits = outputs["dense2"]
    assert logits.shape == (1000, 11)
    np.testing.assert_array_equal(vectors["logits"], logits)
    np.testing.assert_array_equal(vectors["argmax"], logits.argmax(axis=1))
    for name in NAMES:
        np.testing.assert_array_equal(vectors["activations_first50"][name], outputs[name][:50])
