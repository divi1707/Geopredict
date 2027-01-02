"""Can these logs tell mudstone from wackestone in a well the model has not seen?

Uses the training wells only. Run scripts/evaluate.py first.
"""

import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geopredict.config import REPORT_DIR  # noqa: E402
from geopredict.data import load_training  # noqa: E402
from geopredict.features import PEImputer, tree_features  # noqa: E402

MUDSTONE, WACKESTONE = 5, 6


def separability():
    """AUC of a model trained only to split the two facies. 0.5 is a coin flip."""
    train = load_training()
    filled = PEImputer(use_geo=True).fit(train).transform(train)
    rows = train["Facies"].isin([MUDSTONE, WACKESTONE])
    x = tree_features(filled, use_geo=True)[rows].to_numpy()
    y, wells = (train["Facies"][rows] == MUDSTONE).to_numpy(), train["Well"][rows].to_numpy()
    model = ExtraTreesClassifier(
        400, min_samples_leaf=5, max_features=0.3, class_weight="balanced", random_state=0, n_jobs=4
    )
    splits = {
        "random rows": StratifiedKFold(5, shuffle=True, random_state=0),
        "unseen wells": LeaveOneGroupOut(),
    }
    for name, cv in splits.items():
        proba = cross_val_predict(model, x, y, groups=wells, cv=cv, method="predict_proba")[:, 1]
        print(f"Mudstone against wackestone, {name}: AUC {roc_auc_score(y, proba):.2f}")
    # Pooling mixes the scales of nine different models, so also rank within each well.
    each = {w: roc_auc_score(y[wells == w], proba[wells == w])
            for w in dict.fromkeys(wells) if 0 < y[wells == w].mean() < 1}
    print(f"Within each unseen well: mean AUC {np.mean(list(each.values())):.2f}, "
          f"from {min(each.values()):.2f} to {max(each.values()):.2f}")


def trade_off():
    """What happens to the full model when mudstone is favoured more and more."""
    store = np.load(REPORT_DIR / "predictions.npz")
    y = load_training()["Facies"].to_numpy()
    for boost in (1, 2, 4):
        proba = store["full"].copy()
        proba[:, MUDSTONE - 1] *= boost
        pred = proba.argmax(axis=1) + 1
        called, true = pred == MUDSTONE, y == MUDSTONE
        print(
            f"Mudstone x{boost}: accuracy {np.mean(pred == y):.1%}, "
            f"mudstone found {np.mean(called[true]):.0%}, "
            f"mudstone calls that are right {np.mean(true[called]):.0%}"
        )
    pred = store["full"].argmax(axis=1) + 1
    merged = [np.where(v == MUDSTONE, WACKESTONE, v) for v in (y, pred)]
    print(f"Accuracy with the two facies merged: {np.mean(merged[0] == merged[1]):.1%}")


if __name__ == "__main__":
    separability()
    trade_off()
