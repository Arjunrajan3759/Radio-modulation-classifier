"""Train and evaluate the classifier by SNR."""


import csv
import hashlib
import json
import platform
import random
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn

from .config import SEED
from .data import MODULATIONS, PROCESSED, SNRS, make_loaders
from .model import build_model

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FLOAT = ROOT / "artifacts" / "float"
BATCH_SIZE = 256
LR = 0.003


def save_checkpoint(model, path):
    # Store tensor arrays without pickle, including all BatchNorm buffers.
    with path.open("wb") as stream:
        np.savez(stream, **{k: v.detach().cpu().numpy() for k, v in model.state_dict().items()})


def load_checkpoint(path):
    with np.load(path, allow_pickle=False) as state:
        model = build_model([state[f"{i}.weight"].shape[0] for i in (0, 4, 8, 13)])
        model.load_state_dict({k: torch.from_numpy(state[k]) for k in state.files})
    return model.eval()


@torch.inference_mode()
def evaluate(model, loader):
    model.eval()
    batches = [(model(x).argmax(1), y, snr) for x, y, snr in loader]
    pred, labels, db = (torch.cat(items).numpy() for items in zip(*batches))
    correct = pred == labels
    high = db == 18
    confusion = np.zeros((11, 11), dtype=np.int64)
    np.add.at(confusion, (labels[high], pred[high]), 1)
    metrics = {
        "overall": float(correct.mean()),
        "P": float(correct[db >= 0].mean()),
        "per_snr": {str(s): float(correct[db == s].mean()) for s in SNRS},
        "samples": len(labels),
        "P_samples": int((db >= 0).sum()),
    }
    return metrics, pred, confusion


def write_tables(folder, val, test, matrix):
    with (folder / "baseline_per_snr.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["snr_db", "val_accuracy", "test_accuracy"])
        for s in SNRS:
            writer.writerow([s, val["per_snr"][str(s)], test["per_snr"][str(s)]])
    with (folder / "baseline_val_confusion_18.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["actual/predicted", *MODULATIONS])
        for label, row in zip(MODULATIONS, matrix):
            writer.writerow([label, *row])


def train(*, smoke=False):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    loaders = make_loaders(BATCH_SIZE, smoke=smoke)
    model = build_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    folder = FLOAT / "smoke" if smoke else FLOAT
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = folder / "baseline.pt"
    history = []
    best_p = -1.0
    epochs = 1
    while len(history) < epochs:
        start = perf_counter()
        model.train()
        loss_sum = 0.0
        for x, y, _ in loaders["train"]:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(y)
        val, predictions, _ = evaluate(model, loaders["val"])
        seconds = perf_counter() - start
        if seconds > 600:
            raise SystemExit(f"Epoch took {seconds:.3f}s. Stop for human review.")
        if not history:
            epochs = 1 if smoke else min(24, int(1200 / seconds))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs - 1), eta_min=0.0001
            )
        row = {
            "epoch": len(history) + 1, "seconds": seconds,
            "lr": optimizer.param_groups[0]["lr"],
            "loss": loss_sum / len(loaders["train"].dataset),
            "val_P": val["P"], "val_overall": val["overall"],
        }
        history.append(row)
        print(f"epoch {len(history)}/{epochs} {json.dumps(row)}", flush=True)
        if val["P"] > best_p:
            best_p, best_epoch = val["P"], len(history)
            save_checkpoint(model, checkpoint)
            np.save(folder / "baseline_val_predictions.npy", predictions, allow_pickle=False)
        # The scheduler is constructed after the timed first epoch.
        if len(history) > 1:
            scheduler.step()

    selected = load_checkpoint(checkpoint)
    val, predictions, matrix = evaluate(selected, loaders["val"])
    np.testing.assert_array_equal(
        predictions, np.load(folder / "baseline_val_predictions.npy", allow_pickle=False)
    )
    test, _, _ = evaluate(selected, loaders["test"])
    output = folder if smoke else RESULTS
    output.mkdir(parents=True, exist_ok=True)
    write_tables(output, val, test, matrix)
    processed = PROCESSED / "smoke" if smoke else PROCESSED
    report = {
        "seed": SEED, "smoke": smoke, "python": platform.python_version(),
        "versions": {p: version(p) for p in ("numpy", "torch", "matplotlib", "pytest")},
        "split_sha256": hashlib.sha256((processed / "split.npz").read_bytes()).hexdigest(),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "device": str(next(model.parameters()).device), "threads": torch.get_num_threads(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "batch_size": BATCH_SIZE, "epochs": epochs, "best_epoch": best_epoch,
        "history": history, "val_P0": val["P"], "val_overall": val["overall"],
        "test_P": test["P"], "test_overall": test["overall"], "val": val, "test": test,
    }
    (output / "baseline.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("best_epoch", "val_P0", "val_overall",
                                             "test_P", "test_overall")}), flush=True)
