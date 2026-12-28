"""Reproduce every number in the README.

    python scripts/evaluate.py          # leave-one-well-out on the training wells
    python scripts/evaluate.py --blind  # also score the two blind wells

All modelling choices were made with the first command. The blind wells were scored afterwards.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geopredict.config import LOGS, PSEUDO_WELL, REPORT_DIR  # noqa: E402
from geopredict.data import load_blind, load_training  # noqa: E402
from geopredict.metrics import (  # noqa: E402
    block_bootstrap_ci,
    expected_calibration_error,
    fit_temperature,
    summary,
)
from geopredict.model import FaciesModel  # noqa: E402

VARIANTS = {"full": True, "logs_only": False}


def v1_features(df, pe_median):
    """The 18 features of the first version of this project, kept as the baseline."""
    df = df.copy()
    df["PE"] = df.groupby("Well")["PE"].transform(lambda s: s.fillna(s.median())).fillna(pe_median)
    out = df[LOGS + ["NM_M", "RELPOS"]].copy()
    out["GR_PHIND_ratio"] = df["GR"] / (df["PHIND"] + 0.001)
    for curve in LOGS:
        group = df.groupby("Well")[curve]
        out[f"{curve}_mean"] = group.transform(lambda s: s.rolling(3, min_periods=1).mean())
        out[f"{curve}_std"] = group.transform(lambda s: s.rolling(3, min_periods=1).std().fillna(0))
    return out.to_numpy()


def v1_forest():
    return RandomForestClassifier(150, max_depth=20, class_weight="balanced", random_state=42)


def run_fold(train, test, use_geo):
    model = FaciesModel(use_geo).fit(train)
    members = model.member_proba(test)
    members["Ensemble + HMM"] = model.smooth(members["Ensemble"], test["Well"].to_numpy())
    return members


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    train = load_training()
    wells, y = train["Well"].to_numpy(), train["Facies"].to_numpy()
    held_out = [w for w in dict.fromkeys(wells) if w != PSEUDO_WELL]
    real = wells != PSEUDO_WELL
    report = {}

    # Baseline: the original random forest, on random rows and then on unseen wells.
    x = v1_features(train, train["PE"].median())
    x_fit, x_rest, y_fit, y_rest = train_test_split(
        x, y, test_size=0.3, random_state=42, stratify=y
    )
    _, x_test, _, y_test = train_test_split(
        x_rest, y_rest, test_size=0.5, random_state=42, stratify=y_rest
    )
    report["v1_random_rows"] = summary(y_test, v1_forest().fit(x_fit, y_fit).predict(x_test))
    pred = np.zeros(len(y), dtype=int)
    for well in held_out:
        rows = wells == well
        pred[rows] = v1_forest().fit(x[~rows], y[~rows]).predict(x[rows])
    report["v1_unseen_wells"] = summary(y[real], pred[real])

    jobs = [(name, geo, well) for name, geo in VARIANTS.items() for well in held_out]
    folds = Parallel(args.jobs)(
        delayed(run_fold)(train[wells != well], train[wells == well], geo)
        for _, geo, well in jobs
    )
    oof_store = {"facies": y[real], "well": wells[real].astype("U")}
    for name in VARIANTS:
        oof = {}
        for (variant, _, well), members in zip(jobs, folds, strict=True):
            if variant == name:
                for member, proba in members.items():
                    oof.setdefault(member, np.zeros((len(y), 9)))[wells == well] = proba
        result = {m: summary(y[real], p[real].argmax(1) + 1) for m, p in oof.items()}
        final = oof["Ensemble + HMM"]
        correct = final.argmax(1) + 1 == y
        result["ci95"] = block_bootstrap_ci(correct[real], wells[real])
        result["per_well"] = {w: float(correct[wells == w].mean()) for w in held_out}
        result["temperature"] = fit_temperature(final[real], y[real])
        report[f"{name}_unseen_wells"] = result
        oof_store[name] = final[real]
    REPORT_DIR.mkdir(exist_ok=True)

    if args.blind:
        blind = load_blind()
        labelled = blind["Facies"].notna().to_numpy()
        y_blind = blind["Facies"].to_numpy()[labelled].astype(int)
        w_blind = blind["Well"].to_numpy()[labelled]
        forest = v1_forest().fit(x, y)
        # Ordinary LAS files have no geology curves. Version 1 filled them with constants.
        no_geology = blind.assign(NM_M=1, RELPOS=0.5)
        for name, logs in {"v1_blind": blind, "v1_blind_logs_only": no_geology}.items():
            pred = forest.predict(v1_features(logs, train["PE"].median()))[labelled]
            report[name] = summary(y_blind, pred)
        for name, geo in VARIANTS.items():
            model = FaciesModel(geo, n_jobs=args.jobs).fit(train)
            model.temperature = report[f"{name}_unseen_wells"]["temperature"]
            members = model.member_proba(blind)
            smoothed = model.smooth(members["Ensemble"], blind["Well"].to_numpy())
            members["Ensemble + HMM"] = smoothed
            result = {m: summary(y_blind, p[labelled].argmax(1) + 1) for m, p in members.items()}
            proba = model.calibrate(smoothed)[labelled]
            confidence, correct = proba.max(1), proba.argmax(1) + 1 == y_blind
            order = np.argsort(-confidence)
            result["ci95"] = block_bootstrap_ci(correct, w_blind)
            result["per_well"] = {
                w: float(correct[w_blind == w].mean()) for w in dict.fromkeys(w_blind)
            }
            result["ece"] = expected_calibration_error(confidence, correct)
            result["accuracy_at_coverage"] = {
                f"{c}%": float(correct[order[: int(len(order) * c / 100)]].mean())
                for c in (25, 50, 75, 100)
            }
            result["samples"] = int(labelled.sum())
            report[f"{name}_blind"] = result
            oof_store[f"{name}_blind"] = proba
        oof_store["blind_facies"], oof_store["blind_well"] = y_blind, w_blind.astype("U")
        oof_store["blind_depth"] = blind["Depth"].to_numpy()[labelled]

    np.savez_compressed(REPORT_DIR / "predictions.npz", **oof_store)
    (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
