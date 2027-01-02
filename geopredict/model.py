"""The GeoPredict ensemble: ExtraTrees + XGBoost + 1D-CNN, decoded with a facies HMM."""

import hashlib
import json
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from xgboost import XGBClassifier

from .cnn import train_cnn
from .config import CNN_SEEDS, N_CLASSES, TRANSITION_WEIGHT, TREE_WEIGHT
from .decode import smooth, transition_matrix
from .domain import DomainCheck
from .features import PEImputer, cnn_features, tree_features


class FaciesModel:
    """``use_geo=True`` needs NM_M and RELPOS, which a geologist supplies.

    ``use_geo=False`` runs on wireline curves alone, for wells nobody has interpreted yet.
    """

    def __init__(self, use_geo: bool, seed: int = 0, n_jobs: int = 1):
        self.use_geo, self.seed, self.n_jobs = use_geo, seed, n_jobs
        self.temperature = 1.0

    def fit(self, df: pd.DataFrame) -> "FaciesModel":
        """df needs Well, Facies and the input curves, ordered by depth within each well."""
        wells = df["Well"].to_numpy()
        y = df["Facies"].to_numpy(dtype=np.int64) - 1
        self.trained_on = {str(w): int((wells == w).sum()) for w in dict.fromkeys(wells)}
        self.domain = DomainCheck().fit(df)
        self.imputer = PEImputer(self.use_geo).fit(df)
        filled = self.imputer.transform(df)
        x_tree = tree_features(filled, self.use_geo).to_numpy()

        self.extra_trees = ExtraTreesClassifier(
            200, min_samples_leaf=3, max_features=0.3, n_jobs=self.n_jobs, random_state=self.seed
        ).fit(x_tree, y)
        self.xgboost = XGBClassifier(
            n_estimators=200, learning_rate=0.08, max_depth=3, min_child_weight=10,
            subsample=0.7, colsample_bytree=0.3, n_jobs=self.n_jobs, random_state=self.seed,
        ).fit(x_tree, np.unique(y, return_inverse=True)[1])
        seeds = range(self.seed * 100, self.seed * 100 + CNN_SEEDS)
        self.cnn = train_cnn(cnn_features(filled, self.use_geo), y, wells, seeds)
        self.transitions = transition_matrix(y + 1, wells)
        return self

    def member_proba(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        """Unsmoothed probabilities from each member and from the ensemble."""
        filled = self.imputer.transform(df)
        x_tree = tree_features(filled, self.use_geo).to_numpy()
        x_cnn = cnn_features(filled, self.use_geo).to_numpy()

        def nine_classes(proba: np.ndarray) -> np.ndarray:
            # A small training set can lack a facies, and the trees then skip its column.
            full = np.zeros((len(proba), N_CLASSES))
            full[:, self.extra_trees.classes_] = proba
            return full

        out = {
            "ExtraTrees": nine_classes(self.extra_trees.predict_proba(x_tree)),
            "XGBoost": nine_classes(self.xgboost.predict_proba(x_tree)),
            "1D-CNN": self.cnn.predict_proba(x_cnn, df["Well"].to_numpy()),
        }
        trees = (out["ExtraTrees"] + out["XGBoost"]) / 2
        out["Ensemble"] = TREE_WEIGHT * trees + (1 - TREE_WEIGHT) * out["1D-CNN"]
        return out

    def smooth(self, proba: np.ndarray, wells: np.ndarray) -> np.ndarray:
        out = np.empty((len(proba), N_CLASSES))
        for well in dict.fromkeys(wells):
            rows = wells == well
            out[rows] = smooth(proba[rows], self.transitions, TRANSITION_WEIGHT)
        return out

    def calibrate(self, proba: np.ndarray) -> np.ndarray:
        """Temperature scaling. Changes the confidence, never the predicted facies."""
        scaled = np.clip(proba, 1e-9, None) ** (1 / self.temperature)
        return scaled / scaled.sum(axis=1, keepdims=True)

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Calibrated probabilities, shape (samples, 9). Column i is facies i + 1."""
        smoothed = self.smooth(self.member_proba(df)["Ensemble"], df["Well"].to_numpy())
        return self.calibrate(smoothed)

    def save(self, path: Path, **details) -> None:
        """Write the model and a JSON card with its checksum, training wells and versions."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=("xz", 3))
        card = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "use_geo": self.use_geo,
            "trained_on": self.trained_on,
            "versions": {name: version(name) for name in ("numpy", "scikit-learn", "xgboost")},
            **details,
        }
        path.with_suffix(".json").write_text(json.dumps(card, indent=2) + "\n")

    @staticmethod
    def load(path: Path) -> "FaciesModel":
        """Load a model whose checksum matches its card.

        Joblib files can run code when opened. The checksum catches a damaged or swapped file. It
        does not make a model from an untrusted source safe.
        """
        card = json.loads(path.with_suffix(".json").read_text())
        if hashlib.sha256(path.read_bytes()).hexdigest() != card["sha256"]:
            raise ValueError(f"{path.name} does not match the checksum in its model card")
        return joblib.load(path)
