"""The clean-clone run and the full suite are separate invocations."""

import pytest

from radioproof.report import (
    RESULTS, ROOT, check_claims, check_numbers, read, repository, smoke_inputs,
)


@pytest.fixture
def published():
    return ((ROOT / "README.md").read_text(encoding="utf-8"),
            read(RESULTS / "phase7.json"), read(RESULTS / "phase8.json"))


def test_t9_1_clean_clone_evidence():
    smoke = read(RESULTS / "phase9_smoke.json")
    for key, expected in smoke_inputs().items():
        assert smoke[key] == expected
    assert smoke["seed"] == 1337 and smoke["epochs"] == 1
    assert smoke["sizes"] == {"train": 6600, "val": 2200, "test": 2200}
    assert set(smoke["models"]) == {"SmokeBaseline", "Step01"}
    for model in smoke["models"].values():
        assert model["vectors"] == 1000
        assert model["argmax_mismatches"] == model["logit_mismatches"] == 0
        assert 0 < model["build_seconds"] < 900
        assert len(model["lean_widths"]) == 5 and max(model["lean_widths"].values()) <= 32


def test_t9_2_readme_numbers(published):
    text, pruning, proof = published
    assert check_numbers(*published)
    for changed in (text.replace("MACs per input |", "MACs per input 9 |", 1),
                    text.replace("1000 vectors", "999 vectors"), text + "\n42"):
        with pytest.raises(ValueError):
            check_numbers(changed, pruning, proof)


def test_t9_3_claims(published):
    text, pruning, proof = published
    claims = check_claims(*published)
    assert {c for value in claims.values() for c in value.split("/")} == {"C1", "C2", "C3", "C4"}
    with pytest.raises(ValueError):
        check_claims(text.replace("1. Trains", "1. Proves optimality. Trains"), pruning, proof)


def test_t9_5_repo_size():
    stats = repository()
    assert stats["datasets"] == 0 and 0 < stats["largest_bytes"] <= 5_000_000
