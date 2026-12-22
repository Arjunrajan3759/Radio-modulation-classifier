"""Load RadioML data and prepare splits and scales."""

import json
import pickle
from itertools import product
from pathlib import Path

import numpy as np

from .config import RML_PKL, SEED, SPLIT

PROCESSED = Path(__file__).resolve().parents[2] / "data" / "processed"
PARTITIONS = ("train", "val", "test")
MODULATIONS = "8PSK AM-DSB AM-SSB BPSK CPFSK GFSK PAM4 QAM16 QAM64 QPSK WBFM".split()
SNRS = range(-20, 20, 2)


def load_data():
    # Pickle can execute code. Only accept the trusted file in this checkout.
    path = Path(__file__).resolve().parents[2] / RML_PKL
    if path.is_symlink() or path.resolve() != path:
        raise ValueError(f"Unexpected dataset location: {path}")
    with path.open("rb") as stream:
        return pickle.load(stream, encoding="latin1")


def verify_data():
    """Inspect every array, even for a smoke run. No data is written."""
    return _inspect(load_data())


def _inspect(data):
    if not isinstance(data, dict) or not all(
        isinstance(key, tuple) and len(key) == 2
        and isinstance(key[0], str) and type(key[1]) is int
        for key in data
    ):
        raise ValueError("Expected a dictionary keyed by (modulation, integer SNR)")

    shapes, dtypes = set(), set()
    samples = nan_count = inf_count = 0
    for key, array in data.items():
        if not isinstance(array, np.ndarray) or not np.issubdtype(array.dtype, np.number):
            raise ValueError(f"Expected a numeric NumPy array at {key}")
        shapes.add(array.shape)
        dtypes.add(str(array.dtype))
        samples += array.shape[0] if array.ndim else 0
        nan_count += int(np.count_nonzero(np.isnan(array)))
        inf_count += int(np.count_nonzero(np.isinf(array)))

    return {
        "key_count": len(data),
        "modulations": sorted({mod for mod, _ in data}),
        "snrs_db": sorted({snr for _, snr in data}),
        "shapes": sorted(shapes),
        "dtypes": sorted(dtypes),
        "samples": samples,
        "nan_count": nan_count,
        "inf_count": inf_count,
        "valid": (
            data.keys() == set(product(MODULATIONS, SNRS))
            and shapes == {(1000, 2, 128)}
            and nan_count == inf_count == 0
        ),
    }


def input_scale(x, train_indices):
    """Calibrate one scalar over both I/Q channels and all training timesteps."""
    values = np.abs(x[train_indices])
    return float(np.percentile(values, 99.9, overwrite_input=True)) / 127


def _split_indices(smoke):
    """Shuffle within each contiguous (class, SNR) block using a fresh RNG."""
    rng = np.random.default_rng(SEED)
    size = sum(SPLIT)
    blocks = len(MODULATIONS) * len(SNRS)
    shuffled = np.stack([rng.permutation(size) + i * size for i in range(blocks)])
    groups = np.split(shuffled, np.cumsum(SPLIT)[:-1], axis=1)
    if smoke:
        groups = [group[:, :group.shape[1] // 20] for group in groups]
    return {name: group.ravel() for name, group in zip(PARTITIONS, groups)}


def prepare_data(*, smoke=False, output_dir=PROCESSED):
    """Build the arrays once for downstream stages, with no dependence on dict order."""
    data = load_data()
    summary = _inspect(data)
    if not summary["valid"]:
        raise ValueError(f"Unexpected RadioML data: {summary}")

    keys = list(product(MODULATIONS, SNRS))
    x = np.concatenate([data[key] for key in keys], dtype=np.float32)
    del data
    labels = np.arange(len(MODULATIONS), dtype=np.int64)
    y = np.repeat(labels, len(SNRS) * sum(SPLIT))
    snr = np.tile(np.repeat(np.array(SNRS, dtype=np.int64), sum(SPLIT)), len(labels))
    splits = _split_indices(smoke)
    if smoke:
        # Compact indices without moving any example between partitions.
        keep = np.sort(np.concatenate(list(splits.values())))
        x, y, snr = x[keep], y[keep], snr[keep]
        splits = {name: np.searchsorted(keep, idx) for name, idx in splits.items()}

    scale = input_scale(x, splits["train"])
    dest = output_dir / "smoke" if smoke else output_dir
    dest.mkdir(parents=True, exist_ok=True)
    np.savez(dest / "rml2016a.npz", X=x, y=y, snr=snr)
    np.savez(dest / "split.npz", **splits)
    (dest / "scales.json").write_text(
        json.dumps({"s_in": scale}, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "seed": SEED, "smoke": smoke, "s_in": scale,
        "sizes": {name: len(idx) for name, idx in splits.items()},
    }


def make_loaders(batch_size, *, smoke=False, output_dir=PROCESSED):
    """Return CPU loaders yielding (I/Q, class index, SNR), shuffled only for training."""
    import torch
    from torch.utils.data import DataLoader, Subset, TensorDataset

    torch.set_num_threads(4)
    dest = output_dir / "smoke" if smoke else output_dir
    with np.load(dest / "rml2016a.npz", allow_pickle=False) as arrays:
        dataset = TensorDataset(*(torch.from_numpy(arrays[k]) for k in ("X", "y", "snr")))
    with np.load(dest / "split.npz", allow_pickle=False) as splits:
        return {
            name: DataLoader(
                Subset(dataset, splits[name].tolist()),
                batch_size=batch_size,
                shuffle=name == "train",
                generator=torch.Generator().manual_seed(SEED),
                num_workers=0,
            )
            for name in PARTITIONS
        }
