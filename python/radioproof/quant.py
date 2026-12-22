"""Fold batch normalization, calibrate scales and quantize the model."""


import copy

import numpy as np
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval


def fold_bn(model):
    """Fuse evaluation-mode Conv/BN pairs without changing the baseline."""
    folded = copy.deepcopy(model).eval()
    for i, layer in enumerate(folded):
        if isinstance(layer, nn.BatchNorm1d):
            folded[i - 1] = fuse_conv_bn_eval(folded[i - 1], layer)
            folded[i] = nn.Identity()
    return folded


def quantize_input(x, scale):
    return np.clip(np.rint(x.astype(np.float64) / scale), -128, 127).astype(np.int8)


@torch.inference_mode()
def calibrate(folded, train_loader):
    """Estimate hidden ranges from a seeded, shuffled training sample."""
    batches = []
    for x, _, _ in train_loader:
        batches.append(x)
        if len(batches) * train_loader.batch_size >= 8192:
            break
    features = torch.cat(batches)[:8192].to(next(folded.parameters()).dtype)
    count = len(features)
    scales = []
    for start, end in ((0, 4), (4, 8), (8, 12), (12, 15)):
        block = folded[start:end]
        features = torch.cat([block(batch) for batch in features.split(128)])
        peak = float(np.percentile(features.numpy(), 99.99))
        if not np.isfinite(peak) or peak <= 0:
            raise ValueError(f"Invalid calibration range at block {start}: {peak}")
        scales.append(peak / 127)
    return scales, count


def multiplier(ratio):
    for sh in range(40, 7, -1):
        m = round(ratio * (1 << sh))
        if 0 < m < 2**31:
            return {"M": m, "sh": sh}
    raise ValueError(f"Scale ratio cannot be represented: {ratio}")


def quantize(folded, input_scale, hidden_scales):
    """Quantize each weight tensor symmetrically and biases in product units."""
    layers, scales = [], []
    for layer in folded:
        if not isinstance(layer, (nn.Conv1d, nn.Linear)):
            continue
        w = layer.weight.detach().numpy().astype(np.float64)
        sw = float(np.abs(w).max()) / 127
        if sw == 0:
            raise ValueError("Cannot calibrate a zero weight tensor")
        bias_scale = input_scale * sw
        bias = np.rint(layer.bias.detach().numpy().astype(np.float64) / bias_scale)
        if not np.all((-2**31 <= bias) & (bias < 2**31)):
            raise OverflowError("Quantized bias outside INT32")
        if isinstance(layer, nn.Conv1d):
            spec = {"type": "conv1d", "in_ch": layer.in_channels,
                    "out_ch": layer.out_channels, "k": layer.kernel_size[0],
                    "pad": layer.padding[0], "pool": 2}
        else:
            spec = {"type": "dense", "in": layer.in_features, "out": layer.out_features}
        spec["w"] = np.clip(np.rint(w / sw), -127, 127).astype(np.int8).tolist()
        spec["b"] = bias.astype(np.int32).tolist()
        scales.append({"input": input_scale, "weight": sw, "bias": bias_scale})
        if len(layers) < len(hidden_scales):
            input_scale = hidden_scales[len(layers)]
            spec["requant"] = multiplier(bias_scale / input_scale)
        layers.append(spec)
    return layers, scales
