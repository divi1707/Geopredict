"""Draw the README figures from reports/metrics.json and reports/predictions.npz."""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geopredict.config import FACIES, REPORT_DIR  # noqa: E402

OUT = REPORT_DIR / "figures"
GRAY, ORANGE, BLUE, INK = "#b5b3ab", "#eb6834", "#2a78d6", "#33322e"
CODES = [FACIES[i][0] for i in FACIES]
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c9c7bf", "figure.dpi": 160, "savefig.bbox": "tight",
})


def validation(metrics):
    bars = [
        ("Version 1, random rows (inflated)", metrics["v1_random_rows"]["accuracy"], GRAY),
        ("Version 1, blind wells", metrics["v1_blind"]["accuracy"], ORANGE),
        ("Version 2, blind wells", metrics["full_blind"]["Ensemble + HMM"]["accuracy"], BLUE),
    ]
    fig, ax = plt.subplots(figsize=(7.5, 2.2))
    for i, (_, value, color) in enumerate(bars):
        ax.barh(i, 100 * value, color=color, height=0.55)
        ax.text(100 * value + 1, i, f"{100 * value:.1f}%", va="center")
    ax.set_yticks(range(len(bars)), [name for name, _, _ in bars])
    ax.invert_yaxis()
    ax.set(xlim=(0, 100), xlabel="Accuracy (%)")
    ax.tick_params(axis="y", length=0)
    fig.savefig(OUT / "validation.png")
    plt.close(fig)


def confusion(store):
    truth, pred = store["blind_facies"], store["full_blind"].argmax(1) + 1
    keep = truth <= 9
    counts = confusion_matrix(truth[keep], pred[keep], labels=range(1, 10))
    share = counts / counts.sum(axis=1, keepdims=True)
    ramp = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#0d3d78"])
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    ax.imshow(share, cmap=ramp, vmin=0, vmax=1)
    for i in range(9):
        for j in range(9):
            if counts[i, j]:
                ax.text(j, i, counts[i, j], ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.5 else INK)
    ax.set_xticks(range(9), CODES)
    ax.set_yticks(range(9), [f"{c} (n={n})" for c, n in zip(CODES, counts.sum(1), strict=True)])
    ax.set(xlabel="Predicted facies", ylabel="Core description", title="Blind wells, sample counts")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.savefig(OUT / "confusion.png")
    plt.close(fig)


def strips(store):
    colors = ListedColormap([FACIES[i][2] for i in FACIES])
    fig, axes = plt.subplots(2, 2, figsize=(9, 3.4), gridspec_kw={"hspace": 0.12, "wspace": 0.12})
    for col, well in enumerate(("STUART", "CRAWFORD")):
        rows = store["blind_well"] == well
        truth = np.where(store["blind_facies"][rows] <= 9, store["blind_facies"][rows], np.nan)
        pred, depth = store["full_blind"][rows].argmax(1) + 1, store["blind_depth"][rows]
        edges = np.append(depth, depth[-1] + 0.5)
        for ax, values, name in ((axes[0, col], truth, "Core"), (axes[1, col], pred, "Predicted")):
            ax.pcolormesh(edges, [0, 1], values[None, :], cmap=colors, vmin=0.5, vmax=9.5)
            ax.set_yticks([0.5], [name] if col == 0 else [""])
            ax.tick_params(axis="y", length=0)
            ax.spines[:].set_visible(False)
        axes[0, col].set_xticks([])
        axes[0, col].set_title(well, fontsize=10)
        axes[1, col].set_xlabel("Depth (ft)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=FACIES[i][2]) for i in FACIES]
    fig.legend(handles, [FACIES[i][1] for i in FACIES], ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, -0.06), frameon=False, fontsize=8.5)
    fig.savefig(OUT / "blind_wells.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    validation(json.loads((REPORT_DIR / "metrics.json").read_text()))
    predictions = np.load(REPORT_DIR / "predictions.npz")
    confusion(predictions)
    strips(predictions)
