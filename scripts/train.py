"""Train the benchmark models on the nine training wells. Run scripts/evaluate.py first."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geopredict.config import MODEL_DIR, REPORT_DIR  # noqa: E402
from geopredict.data import load_training  # noqa: E402
from geopredict.model import FaciesModel  # noqa: E402


def main():
    train = load_training()
    metrics = json.loads((REPORT_DIR / "metrics.json").read_text())
    for name, use_geo in {"full": True, "logs_only": False}.items():
        model = FaciesModel(use_geo, n_jobs=4).fit(train)
        model.temperature = metrics[f"{name}_unseen_wells"]["temperature"]
        path = MODEL_DIR / f"{name}.joblib"
        scores = metrics[f"{name}_unseen_wells"]["Ensemble + HMM"]
        model.save(path, unseen_well_accuracy=scores["accuracy"])
        print(f"{path.name}: {path.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
