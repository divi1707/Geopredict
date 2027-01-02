"""How much does each extra labelled well help? Training wells only, about five minutes.

    python scripts/learning_curve.py
"""

import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geopredict.config import REPORT_DIR  # noqa: E402
from geopredict.data import load_training  # noqa: E402
from geopredict.model import FaciesModel  # noqa: E402

SIZES, DRAWS = (1, 2, 4, 6, 8), 2


def score(train, well, size, draw, use_geo):
    """Accuracy on ``well`` after training on ``size`` randomly chosen other wells."""
    others = [w for w in dict.fromkeys(train["Well"]) if w != well]
    rng = np.random.default_rng([draw, size, *well.encode()])
    while True:
        chosen = train[train["Well"].isin(rng.choice(others, size, replace=False))]
        # Two wells have no PE log, and the imputer needs one that does.
        if chosen["PE"].notna().any():
            break
    test = train[train["Well"] == well]
    pred = FaciesModel(use_geo).fit(chosen).predict_proba(test).argmax(1) + 1
    return float(np.mean(pred == test["Facies"]))


def main():
    train = load_training()
    wells = list(dict.fromkeys(train["Well"]))
    report = {}
    for name, use_geo in {"full": True, "logs_only": False}.items():
        tasks = [(w, n, d) for n in SIZES for d in range(DRAWS if n < 8 else 1) for w in wells]
        scores = Parallel(4)(delayed(score)(train, *task, use_geo) for task in tasks)
        report[name] = {
            str(n): float(np.mean([s for s, t in zip(scores, tasks, strict=True) if t[1] == n]))
            for n in SIZES
        }
        print(name, report[name])
    (REPORT_DIR / "learning_curve.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
