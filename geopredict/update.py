"""Add newly cored wells, and replace the deployed model only if that does not make it worse.

The current model is the champion. The challenger has the same design but also learns from the new
wells. Both are scored on the same held-out wells, so the comparison is paired.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from .config import GEO, LOGS, N_CLASSES, STEP_FT
from .data import copied_rows
from .model import FaciesModel

MIN_SAMPLES = 50
# Fixed before the gate was first run.
MIN_MEAN_GAIN = 0.0
MAX_WELL_LOSS = 0.05


class RejectedWell(ValueError):
    """The labelled well cannot be used for training."""


def check_new_wells(new: pd.DataFrame, old: pd.DataFrame, use_geo: bool) -> pd.DataFrame:
    """Return the usable labelled rows, or say why the data cannot be trusted."""
    required = ["Well", "Depth", "Facies"] + [c for c in LOGS if c != "PE"]
    required += GEO if use_geo else []
    missing = [c for c in required if c not in new]
    if missing:
        raise RejectedWell(f"Missing columns: {', '.join(missing)}")
    new = new.copy()
    if "PE" not in new:
        new["PE"] = np.nan
    new = new.dropna(subset=required)
    new = new[new["Facies"].isin(range(1, N_CLASSES + 1))]
    new = new.sort_values(["Well", "Depth"]).reset_index(drop=True)
    clash = set(new["Well"]) & set(old["Well"])
    if clash:
        raise RejectedWell(f"Already in the training set: {', '.join(sorted(clash))}")
    copies = copied_rows(new, old)
    if copies:
        raise RejectedWell(f"{copies} rows are copies of existing training rows, which leaks.")
    for well, rows in new.groupby("Well"):
        if len(rows) < MIN_SAMPLES:
            raise RejectedWell(f"{well} has {len(rows)} labelled samples, {MIN_SAMPLES} needed.")
        step = rows["Depth"].diff().median()
        if abs(step - STEP_FT) > 0.01:
            raise RejectedWell(f"{well} is sampled every {step:g} ft. Resample it to {STEP_FT} ft.")
    if new.empty:
        raise RejectedWell("No rows have all the logs and a facies from 1 to 9.")
    return new


@dataclass
class Decision:
    promote: bool
    reason: str
    champion_on_new_wells: dict[str, float]
    champion: dict[str, float]
    challenger: dict[str, float]

    def as_dict(self) -> dict:
        return asdict(self)


def decide(champion: dict, challenger: dict, on_new: dict) -> Decision:
    """Promote if accuracy does not fall on average and no single well gets much worse."""
    change = {w: challenger[w] - champion[w] for w in champion}
    mean, worst = np.mean(list(change.values())), min(change, key=change.get)
    text = f"Mean change {100 * mean:+.1f} points, worst well {worst} {100 * change[worst]:+.1f}."
    promote = bool(mean >= MIN_MEAN_GAIN and change[worst] >= -MAX_WELL_LOSS)
    return Decision(promote, text, on_new, champion, challenger)


def _score(train: pd.DataFrame, test: pd.DataFrame, use_geo: bool) -> dict[str, float]:
    pred = FaciesModel(use_geo).fit(train).predict_proba(test).argmax(1) + 1
    right = pd.Series(pred == test["Facies"].to_numpy(), index=test["Well"].to_numpy())
    return {str(w): float(v) for w, v in right.groupby(level=0).mean().items()}


def compare(old: pd.DataFrame, new: pd.DataFrame, use_geo: bool, jobs: int = 4) -> Decision:
    """Score champion and challenger on every old well, each time leaving that well out."""
    both = pd.concat([old, new], ignore_index=True)
    wells = list(dict.fromkeys(old["Well"]))
    tasks = [(old, new)]  # the new wells are a fresh blind test of the champion
    tasks += [(d[d["Well"] != w], old[old["Well"] == w]) for d in (old, both) for w in wells]
    tasks = [(a.reset_index(drop=True), b.reset_index(drop=True)) for a, b in tasks]
    scores = Parallel(jobs)(delayed(_score)(a, b, use_geo) for a, b in tasks)
    merged = [{k: v for s in part for k, v in s.items()}
              for part in (scores[1 : 1 + len(wells)], scores[1 + len(wells) :])]
    return decide(*merged, scores[0])
