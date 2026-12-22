"""Validate the measured Phase 3 evidence. Human approval is separate."""

import json

import pytest

from spike import RESULTS, SEED, make_layers, width_python


SHAPES = {
    "conv1": (10, 32, -128), "conv2": (160, 32, 0), "conv3": (96, 32, 0),
    "dense1": (512, 32, 0), "dense2": (32, 11, 0), "dense1_2x": (512, 64, 0),
}


@pytest.fixture(scope="module")
def report():
    return json.loads((RESULTS / "phase3.json").read_text(encoding="utf-8"))


def test_t3_1_measurements(report):
    assert report["seed"] == SEED == 1337
    assert set(report["layers"]) == set(SHAPES)
    for name, (fan, outputs, lo) in SHAPES.items():
        layer = report["layers"][name]
        assert (layer["fan_in"], layer["outputs"], layer["box"]) == (fan, outputs, [lo, 127])
        for option in "ABC":
            measurement = layer[option]
            assert measurement["exit"] == 0
            assert measurement["seconds"] > 0 and measurement["peak_bytes"] > 0
            if option != "C":
                assert "does not depend on any axioms" in measurement["output"]
    assert report["model_A"]["exit"] == 0
    assert 0 < report["model_A"]["seconds"] < 900
    assert report["model_A"]["output"].count("does not depend on any axioms") == 5


def test_t3_2_all_neurons(report):
    layers = make_layers()
    assert layers["dense1_2x"][:32] == layers["dense1"]
    for name, (fan, outputs, lo) in SHAPES.items():
        rows = layers[name]
        assert len(rows) == outputs
        assert all(len(w) == fan and min(w) >= -127 and max(w) <= 127 for w, _ in rows)
        expected = [width_python(w, bias, lo) for w, bias in rows]
        layer = report["layers"][name]
        assert layer["lean"] == layer["python"] == expected
        assert layer["width"] == max(expected)


def test_t3_3_negative(report):
    trial = report["negative"]
    assert trial["exit"] == 0
    assert trial["output"].splitlines() == ["false", "true", "false"]
    assert width_python([127], 0, -128) == 15
    assert width_python([-1], 128, 1, 1) == 9


def test_literal_and_scaling(report):
    assert report["method"]["literal_elements"] == 16384
    assert report["literal_retry"]["exit"] == 0
    assert report["literal_retry"]["peak_bytes"] > 0
    for option in "ABC":
        for key in ("time_ratio", "memory_ratio"):
            assert report["summary"][option][key] > 0
