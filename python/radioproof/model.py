"""Build the CNN and rebuild it with new channel counts."""


import torch
from torch import nn


def build_model(channels=(32, 32, 32, 32)):
    """Three time-domain convolution blocks followed by channel-major flattening."""
    c1, c2, c3, hidden = channels
    layers = []
    for inputs, outputs, kernel in ((2, c1, 5), (c1, c2, 5), (c2, c3, 3)):
        layers.extend([
            nn.Conv1d(inputs, outputs, kernel, padding=kernel // 2),
            nn.BatchNorm1d(outputs),
            nn.ReLU(),
            nn.MaxPool1d(2),
        ])
    return nn.Sequential(
        *layers, nn.Flatten(), nn.Linear(c3 * 16, hidden), nn.ReLU(), nn.Linear(hidden, 11)
    )


@torch.no_grad()
def rebuild_model(model, keep):
    """Copy retained outputs, their BN state and matching downstream inputs."""
    smaller = build_model([len(indices) for indices in keep])
    inputs = torch.arange(2)
    for index, outputs in zip((0, 4, 8), keep[:3], strict=True):
        src, dst = model[index], smaller[index]
        dst.weight.copy_(src.weight[outputs][:, inputs])
        dst.bias.copy_(src.bias[outputs])
        old_bn, new_bn = model[index + 1], smaller[index + 1]
        for key in ("weight", "bias", "running_mean", "running_var"):
            getattr(new_bn, key).copy_(getattr(old_bn, key)[outputs])
        new_bn.num_batches_tracked.copy_(old_bn.num_batches_tracked)
        inputs = outputs
    columns = (inputs[:, None] * 16 + torch.arange(16)).flatten()
    hidden = keep[3]
    smaller[13].weight.copy_(model[13].weight[hidden][:, columns])
    smaller[13].bias.copy_(model[13].bias[hidden])
    smaller[15].weight.copy_(model[15].weight[:, hidden])
    smaller[15].bias.copy_(model[15].bias)
    return smaller.train(model.training)
