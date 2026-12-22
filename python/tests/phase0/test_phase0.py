"""Phase 0 integration checks. Run from the project virtual environment."""

import json
import platform
import random
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pytest

from radioproof.config import RML_PKL, SEED

ROOT = Path(__file__).resolve().parents[3]
LEAN = ROOT / "lean"


def run(*args, cwd=ROOT):
    result = subprocess.run(
        args, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        encoding="utf-8", errors="replace",
    )
    assert result.returncode == 0, result.stdout
    return result.stdout.strip()


@pytest.fixture(scope="module")
def evidence():
    gates = {}
    yield gates
    if len(gates) == 4:
        report = {"seed": SEED, "gates": gates}
        (ROOT / "results" / "phase0.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )


def test_t0_1_cpu_environment(evidence):
    import numpy
    import torch

    random.seed(SEED)
    numpy.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    assert torch.version.cuda is None and not torch.cuda.is_available()
    assert torch.ones(1).device.type == "cpu"
    pins = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    versions = {pkg: version(pkg) for pkg in ("numpy", "torch", "matplotlib", "pytest")}
    for pkg, installed in versions.items():
        assert f"{pkg}=={installed}" in pins
    evidence["T0.1"] = {"python": platform.python_version(), "versions": versions,
                        "cuda_available": torch.cuda.is_available()}


def test_t0_2_lean_build(evidence):
    pin = (LEAN / "lean-toolchain").read_text(encoding="utf-8").strip()
    actual = run("lean", "--version", cwd=LEAN)
    assert pin == "leanprover/lean4:v" + actual.split("version ", 1)[1].split(",")[0]
    build = run("lake", "build", cwd=LEAN)
    evidence["T0.2"] = {"toolchain": pin, "lean": actual, "build": build}


def test_t0_3_dataset(evidence):
    stats = json.loads(run(sys.executable, "-m", "radioproof.cli", "verify-data"))
    assert stats["valid"] and stats["key_count"] == 220
    assert len(stats["modulations"]) == 11
    assert stats["snrs_db"] == list(range(-20, 20, 2))
    assert stats["shapes"] == [[1000, 2, 128]]
    assert stats["samples"] == 220000
    assert stats["nan_count"] == stats["inf_count"] == 0
    evidence["T0.3"] = stats


def test_t0_4_git_hygiene(evidence):
    paths = [str(RML_PKL), "data/processed/probe", "artifacts/probe",
             "lean/.lake/probe", ".venv/probe"]
    ignored = run("git", "check-ignore", "-v", *paths).splitlines()
    assert [line.split("\t")[-1] for line in ignored] == paths
    assert all(line.startswith(".gitignore:") for line in ignored)
    patterns = ["*.pkl", "*.npz", "data/processed/", "artifacts/", "lean/.lake/", ".venv/"]
    assert not run("git", "ls-files", "--", *patterns)
    status = run("git", "status", "--short", "--untracked-files=all", "--", *patterns)
    assert not status
    evidence["T0.4"] = {"ignored": ignored, "data_status": status}
