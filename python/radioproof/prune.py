"""Prune filters and neurons and record each step."""


import copy
import csv
import hashlib
import json
import math
import platform
import random
from importlib.metadata import version
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .config import MIN_UNITS, PRUNE_STEP_FRACTION, PRUNE_TOLERANCE_PTS, SEED
from .data import PROCESSED, make_loaders
from .model import rebuild_model
from .train import BATCH_SIZE, FLOAT, RESULTS, evaluate, load_checkpoint, save_checkpoint

PRUNABLE = (0, 4, 8, 13)


def retained_indices(model):
    keep = []
    for i in PRUNABLE:
        weights = model[i].weight.detach().flatten(1)
        n = len(weights)
        drop = min(n - MIN_UNITS, max(1, math.ceil(n * PRUNE_STEP_FRACTION)))
        order = weights.abs().sum(1).argsort(stable=True)
        keep.append(order[drop:].sort().values)
    return keep


def dimensions(model):
    channels = [len(model[i].weight) for i in PRUNABLE]
    params = sum(p.numel() for p in model.parameters())
    macs = sum(model[i].weight.numel() * positions
               for i, positions in ((0, 128), (4, 64), (8, 32), (13, 1), (15, 1)))
    return {"channels": channels, "params": params, "macs": macs}


@torch.inference_mode()
def rebuild_error(parent, smaller, keep, probe):
    """Mask activations independently of the weight slicing, using double for both graphs."""
    masked = copy.deepcopy(parent).eval().double()
    rebuilt = copy.deepcopy(smaller).eval().double()
    for i, indices in zip((3, 7, 11, 14), keep, strict=True):
        def mask(_module, _inputs, output, retained=indices):
            result = torch.zeros_like(output)
            result[:, retained] = output[:, retained]
            return result
        masked[i].register_forward_hook(mask)
    return max((masked(x.double()) - rebuilt(x.double())).abs().max().item()
               for x in probe.split(64))


def fine_tune(model, loader, epochs):
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    updates = epochs * len(loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=updates - 1, eta_min=1e-4
    )
    model.train()
    start = perf_counter()
    for epoch in range(epochs):
        for x, y, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            scheduler.step()
        print(f"  epoch {epoch + 1}/{epochs} elapsed {perf_counter() - start:.1f}s", flush=True)
    return perf_counter() - start


def accepted(val_p, p0):
    return val_p >= p0 - PRUNE_TOLERANCE_PTS / 100


def select_step(val_scores, p0):
    """The caller supplies only validation P, one final attempt per width."""
    return max(i for i, p in enumerate(val_scores) if accepted(p, p0))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def trajectory(parent, train_loader, val_loader, p0, folder, *, smoke=False):
    metrics, _, _ = evaluate(parent, val_loader)
    if metrics["P"] != p0:
        raise ValueError(f"Baseline val P mismatch: {metrics['P']} vs {p0}")
    rows = [{"step": 0, **dimensions(parent), "checkpoint": "baseline.pt",
             "val_P": p0, "val_overall": metrics["overall"], "accepted": True,
             "attempts": [], "checkpoint_sha256": digest(folder / "baseline.pt")}]
    dataset = val_loader.dataset
    indices = np.random.default_rng(SEED).choice(dataset.indices, 1024, replace=False)
    probe = dataset.dataset.tensors[0][indices]
    while max(rows[-1]["channels"]) > MIN_UNITS:
        step = len(rows)
        keep = retained_indices(parent)
        initial = rebuild_model(parent, keep)
        error = rebuild_error(parent, initial, keep, probe)
        if not error <= 1e-5:
            raise ValueError(f"Step {step} masked vs rebuilt max logit difference {error}")
        row = {"step": step, **dimensions(initial), "max_abs_diff": error,
               "kept": [k.tolist() for k in keep], "attempts": []}
        state = train_loader.generator.get_state()
        for epochs in ((1,) if smoke else (3, 10)):
            candidate = copy.deepcopy(initial)
            train_loader.generator.set_state(state)
            print(f"Step {step}: {row['channels']}, {epochs} epochs, diff {error}", flush=True)
            seconds = fine_tune(candidate, train_loader, epochs)
            val, _, _ = evaluate(candidate, val_loader)
            stats = {"val_P": val["P"], "val_overall": val["overall"],
                     "accepted": accepted(val["P"], p0)}
            row["attempts"].append({"epochs": epochs, "seconds": seconds, **stats})
            print(stats, flush=True)
            if stats["accepted"]:
                break
        path = folder / f"step_{step:02d}.pt"
        save_checkpoint(candidate, path)
        row.update(**stats, checkpoint=path.name, checkpoint_sha256=digest(path))
        rows.append(row)
        if not stats["accepted"] or smoke:
            break
        parent = candidate
    return rows, select_step([r["val_P"] for r in rows], p0)


def report_test(rows, selected, loader, folder):
    for row in rows:
        row["selected"] = row["step"] == selected
        model = load_checkpoint(folder / row["checkpoint"])
        metrics, _, _ = evaluate(model, loader)
        row.update(test_P=metrics["P"], test_overall=metrics["overall"],
                   test_samples=metrics["samples"], test_P_samples=metrics["P_samples"])


def prune(*, smoke=False):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    folder = FLOAT / "smoke" if smoke else FLOAT
    processed = PROCESSED / "smoke" if smoke else PROCESSED
    result = folder if smoke else RESULTS
    baseline = json.loads((result / "baseline.json").read_text(encoding="utf-8"))
    path = folder / "baseline.pt"
    if digest(path) != baseline["checkpoint_sha256"] or (
        digest(processed / "split.npz") != baseline["split_sha256"]
    ):
        raise ValueError("Checkpoint or split differs from Phase 2")
    loaders = make_loaders(BATCH_SIZE, smoke=smoke)
    p0 = baseline["val_P0"]
    rows, selected = trajectory(load_checkpoint(path), loaders["train"], loaders["val"],
                                p0, folder, smoke=smoke)
    print(f"Selection fixed at step {selected}. Evaluating test split.", flush=True)
    report_test(rows, selected, loaders["test"], folder)
    report = {
        "seed": SEED, "python": platform.python_version(), "smoke": smoke,
        "versions": {p: version(p) for p in ("torch", "numpy", "pytest", "matplotlib")},
        "split_sha256": baseline["split_sha256"], "val_P0": p0,
        "threshold": p0 - PRUNE_TOLERANCE_PTS / 100, "selected_step": selected,
        "probe_size": 1024, "steps": rows,
        "params_reduction": 1 - rows[selected]["params"] / rows[0]["params"],
        "macs_reduction": 1 - rows[selected]["macs"] / rows[0]["macs"],
    }
    (result / "phase7.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n",
                                        encoding="utf-8")
    fields = ["step", "channels", "params", "macs", "val_P", "val_overall", "test_P",
              "test_overall", "accepted", "selected", "checkpoint"]
    with (result / "pruning.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return report
