"""Combine per-sample probabilities with how facies follow one another in depth."""

import numpy as np

from .config import N_CLASSES


def transition_matrix(facies: np.ndarray, wells: np.ndarray) -> np.ndarray:
    """P(facies at the next sample | facies here), counted within wells. Facies are 1 to 9."""
    counts = np.ones((N_CLASSES, N_CLASSES))
    for well in dict.fromkeys(wells):
        sequence = facies[wells == well] - 1
        np.add.at(counts, (sequence[:-1], sequence[1:]), 1)
    return counts / counts.sum(axis=1, keepdims=True)


def smooth(proba: np.ndarray, transitions: np.ndarray, weight: float) -> np.ndarray:
    """Forward-backward pass of a hidden Markov model for one well.

    ``weight`` tempers the transitions: 0 returns the input, 1 is the full HMM. The full HMM
    trusts bed continuity too much, because neighbouring model outputs are already correlated.
    """
    step = transitions**weight
    n = len(proba)
    emission = np.clip(proba, 1e-6, None)
    forward, backward = np.empty_like(emission), np.ones_like(emission)
    forward[0] = emission[0] / emission[0].sum()
    for i in range(1, n):
        value = (forward[i - 1] @ step) * emission[i]
        forward[i] = value / value.sum()
    for i in range(n - 2, -1, -1):
        value = step @ (emission[i + 1] * backward[i + 1])
        backward[i] = value / value.sum()
    posterior = forward * backward
    return posterior / posterior.sum(axis=1, keepdims=True)
