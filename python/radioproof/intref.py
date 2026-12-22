"""Run the integer reference forward pass."""


import numpy as np

NAMES = ("conv1", "conv2", "conv3", "dense1", "dense2")


def integers(value, lo, hi):
    a = np.asarray(value)
    if not np.issubdtype(a.dtype, np.signedinteger):
        raise TypeError(f"Expected signed integer data, got {a.dtype}")
    if int(a.min()) < lo or int(a.max()) > hi:
        raise ValueError("Integer tensor outside its specified range")
    return a


def requant(acc, M, sh):
    if type(M) is not int or type(sh) is not int or not (0 < M < 2**31 and 8 <= sh <= 40):
        raise ValueError("Invalid integer multiplier or shift")
    offset = 1 << (sh - 1)
    limit = (2**63 - 1 - offset) // M
    wide = integers(acc, -limit, limit).astype(np.int64, copy=False)
    return np.clip((wide * M + offset) // (1 << sh), 0, 127).astype(np.int8)


def accumulate(rows, weights, bias, wrap, *, extrema=None):
    """Ordered prefix sums. INT64 is exact here by the fan-in and operand limits."""
    dtype = np.int32 if wrap else np.int64
    nout, fan = weights.shape
    if fan * 128 * 127 + 2**31 >= 2**63:
        raise OverflowError("Reference accumulator would require wider integers")
    out = np.empty((len(rows), nout), dtype=dtype)
    low, high = int(bias.min()), int(bias.max())
    # Tile output positions to bound temporary storage for every MAC prefix.
    step = max(1, 524288 // (fan * nout))
    for start in range(0, len(rows), step):
        tile = rows[start:start + step]
        terms = np.multiply(tile[:, None, :], weights[None, :, :], dtype=dtype)
        terms[:, :, 0] += bias.astype(dtype, copy=False)
        np.add.accumulate(terms, axis=2, dtype=dtype, out=terms)
        low, high = min(low, int(terms.min())), max(high, int(terms.max()))
        out[start:start + step] = terms[:, :, -1]
    if extrema is not None:
        extrema.update(min_prefix=low, max_prefix=high)
    return out, max(abs(low), abs(high))


def forward(layers, inputs, *, wrap=False, signed=False):
    """Run quantized inputs through integer MACs, returning all layer outputs."""
    x = integers(inputs, -128, 127)
    if x.shape[1:] != (2, 128) or len(layers) != len(NAMES):
        raise ValueError("Unexpected input or layer count")
    activations, observed = {}, {}
    for name, layer in zip(NAMES, layers):
        weights = integers(layer["w"], -127, 127)
        bias = integers(layer["b"], -(2**31), 2**31 - 1)
        conv = layer["type"] == "conv1d"
        batch = len(x)
        if conv:
            padded = np.pad(x, ((0, 0), (0, 0), (layer["pad"], layer["pad"])))
            windows = np.lib.stride_tricks.sliding_window_view(padded, layer["k"], axis=2)
            # [batch,time,channel,kernel] fixes the innermost summation order.
            rows = windows.transpose(0, 2, 1, 3).reshape(-1, layer["in_ch"] * layer["k"])
        else:
            rows = x.reshape(batch, -1)
        limits = {}
        acc, peak = accumulate(rows, weights.reshape(len(bias), -1), bias, wrap,
                               extrema=limits if signed else None)
        if conv:
            acc = acc.reshape(batch, -1, len(bias)).transpose(0, 2, 1)
        observed[name] = {**limits, "max_abs_prefix": peak,
                          "max_abs_acc": max(abs(int(acc.min())), abs(int(acc.max())))}
        if "requant" in layer:
            x = requant(acc, **layer["requant"])
            if conv:
                x = np.maximum(x[:, :, ::2], x[:, :, 1::2])
        else:
            x = integers(acc, -(2**31), 2**31 - 1).astype(np.int32)
        activations[name] = x
    return activations, observed
