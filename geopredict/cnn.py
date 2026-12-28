"""Dilated 1D-CNN over depth.

Training uses PyTorch (``train_cnn``). Prediction uses the NumPy ``CNN`` class, so the
deployed dashboard does not need a deep learning framework installed.

Four residual convolutions with dilations 1, 2, 4 and 8 see 31 samples, about 15 ft of rock.
"""

import numpy as np
from scipy.special import erf, softmax

from .config import LOGS, N_CLASSES

DILATIONS = (1, 2, 4, 8)


def _gelu(x: np.ndarray) -> np.ndarray:
    return x * 0.5 * (1 + erf(x / np.sqrt(2)))


def _conv(x: np.ndarray, weight: np.ndarray, bias: np.ndarray, dilation: int = 1) -> np.ndarray:
    """1D convolution with zero 'same' padding. x is (channels, depth)."""
    kernel = weight.shape[2]
    pad = dilation * (kernel - 1) // 2
    padded = np.pad(x, ((0, 0), (pad, pad)))
    depth = x.shape[1]
    out = np.repeat(bias[:, None], depth, axis=1)
    for k in range(kernel):
        out = out + weight[:, :, k] @ padded[:, k * dilation : k * dilation + depth]
    return out


class CNN:
    """Inference for a set of networks trained with different random seeds."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, networks: list[dict]):
        self.mean, self.std, self.networks = mean, std, networks

    def predict_proba(self, x: np.ndarray, wells: np.ndarray) -> np.ndarray:
        scaled = (np.asarray(x) - self.mean) / self.std
        proba = np.zeros((len(scaled), N_CLASSES))
        for well in dict.fromkeys(wells):
            rows = wells == well
            for net in self.networks:
                proba[rows] += softmax(self._forward(net, scaled[rows].T), axis=0).T
        return proba / len(self.networks)

    @staticmethod
    def _forward(net: dict, x: np.ndarray) -> np.ndarray:
        x = _gelu(_conv(x, net["inp.weight"], net["inp.bias"]))
        for i, dilation in enumerate(DILATIONS):
            x = x + _gelu(_conv(x, net[f"blocks.{i}.weight"], net[f"blocks.{i}.bias"], dilation))
        return _conv(x, net["out.weight"], net["out.bias"])


def build_network(n_inputs: int, hidden: int = 48, dropout: float = 0.4):
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Network(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(n_inputs, hidden, 1)
            self.blocks = nn.ModuleList(
                [nn.Conv1d(hidden, hidden, 3, padding=d, dilation=d) for d in DILATIONS]
            )
            self.out = nn.Conv1d(hidden, N_CLASSES, 1)

        def _drop(self, x: torch.Tensor) -> torch.Tensor:
            return F.dropout1d(x, dropout, self.training)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self._drop(F.gelu(self.inp(x)))
            for block in self.blocks:
                x = x + self._drop(F.gelu(block(x)))
            return self.out(x)

    return Network()


def train_network(x, y, wells, seed: int, epochs: int = 120, window: int = 64, batch: int = 16):
    """Train one network on random depth windows and return its weights as arrays.

    Each window's logs are randomly shifted and rescaled. That imitates calibration differences
    between wells, which is the main thing that breaks when moving to a new well.
    """
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sequences = [
        (torch.tensor(x[wells == w].T, dtype=torch.float32), torch.tensor(y[wells == w]))
        for w in dict.fromkeys(wells)
    ]
    lengths = np.array([len(labels) for _, labels in sequences], dtype=float)
    net = build_network(x.shape[1])
    steps = epochs * max(1, len(y) // (window * batch))
    optimizer = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 5e-3, total_steps=steps)
    n_logs = len(LOGS)

    for _ in range(steps):
        inputs, targets = [], []
        for j in rng.choice(len(sequences), batch, p=lengths / lengths.sum()):
            logs, labels = sequences[j]
            start = rng.integers(-window // 2, max(1, len(labels) - window // 2))
            low, high = max(0, start), min(len(labels), start + window)
            shift, scale = torch.zeros(x.shape[1], 1), torch.ones(x.shape[1], 1)
            shift[:n_logs] = 0.225 * torch.randn(n_logs, 1)
            scale[:n_logs] += 0.15 * torch.randn(n_logs, 1)
            crop = logs[:, low:high] * scale + shift
            crop = crop + 0.075 * torch.randn_like(crop)
            pad = (0, window - (high - low))
            inputs.append(F.pad(crop, pad))
            targets.append(F.pad(labels[low:high], pad, value=-100))
        loss = F.cross_entropy(
            net(torch.stack(inputs)), torch.stack(targets), label_smoothing=0.1, ignore_index=-100
        )
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        optimizer.step()
        schedule.step()
    return {name: value.detach().numpy().copy() for name, value in net.state_dict().items()}


def train_cnn(x, y, wells, seeds) -> CNN:
    """x is (samples, features), y holds zero-based classes."""
    import torch

    torch.set_num_threads(1)
    x, wells = np.asarray(x), np.asarray(wells)
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-9
    scaled = (x - mean) / std
    return CNN(mean, std, [train_network(scaled, y, wells, seed) for seed in seeds])
