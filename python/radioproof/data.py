"""Load RadioML data and prepare splits and scales."""

import pickle
from itertools import product
from pathlib import Path

import numpy as np

from .config import RML_PKL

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
    data = load_data()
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


def prepare_data():
    raise NotImplementedError
