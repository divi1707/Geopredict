"""Scores used in the reports."""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score

from .config import ADJACENT, N_CLASSES


def summary(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Accuracy, macro F1 over the nine classes, and accuracy counting adjacent facies as right."""
    y, pred = np.asarray(y, dtype=int), np.asarray(pred, dtype=int)
    near = [p == t or p in ADJACENT.get(t, ()) for t, p in zip(y, pred, strict=True)]
    return {
        "accuracy": float(np.mean(y == pred)),
        "macro_f1": float(
            f1_score(y, pred, labels=range(1, N_CLASSES + 1), average="macro", zero_division=0)
        ),
        "adjacent_accuracy": float(np.mean(near)),
    }


def paired_wells(new: dict[str, float], old: dict[str, float]) -> dict:
    """Compare two models well by well. The well, not the sample, is the independent unit."""
    change = np.array([new[w] - old[w] for w in old])
    return {
        "mean_change": float(change.mean()),
        "wells_better": int((change > 0).sum()),
        "wells": len(change),
        "wilcoxon_p": float(wilcoxon(change).pvalue) if change.any() else 1.0,
    }


def block_bootstrap_ci(correct, wells, block: int = 20, n: int = 2000, seed: int = 0):
    """95% interval for accuracy, resampling 10 ft blocks because neighbours are not independent."""
    correct, wells = np.asarray(correct, dtype=float), np.asarray(wells)
    blocks = [
        chunk
        for well in dict.fromkeys(wells)
        for chunk in np.array_split(correct[wells == well], max(1, (wells == well).sum() // block))
    ]
    sums, sizes = np.array([b.sum() for b in blocks]), np.array([len(b) for b in blocks])
    picks = np.random.default_rng(seed).integers(0, len(blocks), (n, len(blocks)))
    scores = sums[picks].sum(axis=1) / sizes[picks].sum(axis=1)
    return [float(q) for q in np.quantile(scores, [0.025, 0.975])]


def expected_calibration_error(confidence, correct, bins: int = 10) -> float:
    confidence, correct = np.asarray(confidence), np.asarray(correct, dtype=float)
    which = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(
        sum(
            (which == b).mean() * abs(correct[which == b].mean() - confidence[which == b].mean())
            for b in np.unique(which)
        )
    )


def fit_temperature(proba: np.ndarray, y: np.ndarray) -> float:
    """Temperature that minimises log loss. y holds facies 1 to 9."""
    logp, rows = np.log(np.clip(proba, 1e-9, None)), np.arange(len(y))

    def loss(log_t: float) -> float:
        z = logp / np.exp(log_t)
        z = z - np.logaddexp.reduce(z, axis=1, keepdims=True)
        return -z[rows, np.asarray(y, dtype=int) - 1].mean()

    return float(np.exp(minimize_scalar(loss, bounds=(-1.5, 1.5), method="bounded").x))
