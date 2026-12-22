"""Build the CNN and rebuild it with new channel counts."""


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


def rebuild_model():
    raise NotImplementedError
