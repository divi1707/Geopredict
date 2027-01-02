"""Reproduce every number in the README.

    python scripts/evaluate.py          # leave-one-well-out on the training wells
    python scripts/evaluate.py --blind  # also score the two blind wells

All modelling choices were made with the first command. Version 2 was scored on the blind wells
before version 3 was designed, so the version 3 blind score is a second look, not a first.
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

from geopredict.config import LOGS, REPORT_DIR  # noqa: E402
from geopredict.data import load_blind, load_training  # noqa: E402
from geopredict.metrics import (  # noqa: E402
    block_bootstrap_ci,
    expected_calibration_error,
    fit_temperature,
    paired_wells,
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


def trivial_predictions(train, test):
    """What accuracy looks like with no logs at all."""
    common = train["Facies"].mode()[0]
    by_marine = train.groupby("NM_M")["Facies"].agg(lambda s: s.mode()[0])
    return {
        "most_common_facies": np.full(len(test), common),
        "most_common_per_marine_flag": test["NM_M"].map(by_marine).fillna(common).to_numpy(),
    }


def by_well(correct, wells):
    return {str(w): float(correct[wells == w].mean()) for w in dict.fromkeys(wells)}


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
    held_out = list(dict.fromkeys(wells))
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
    trivial = {}
    for well in held_out:
        rows = wells == well
        pred[rows] = v1_forest().fit(x[~rows], y[~rows]).predict(x[rows])
        for name, guess in trivial_predictions(train[~rows], train[rows]).items():
            trivial.setdefault(name, np.zeros(len(y), dtype=int))[rows] = guess
    v1_wells = by_well(pred == y, wells)
    report["v1_unseen_wells"] = summary(y, pred) | {"per_well": v1_wells}
    report["trivial_unseen_wells"] = {name: summary(y, p) for name, p in trivial.items()}

    jobs = [(name, geo, well) for name, geo in VARIANTS.items() for well in held_out]
    folds = Parallel(args.jobs)(
        delayed(run_fold)(train[wells != well], train[wells == well], geo)
        for _, geo, well in jobs
    )
    # Contest labels are not stored: they are not ours to redistribute.
    oof_store = {"well": wells.astype("U")}
    for name in VARIANTS:
        oof = {}
        for (variant, _, well), members in zip(jobs, folds, strict=True):
            if variant == name:
                for member, proba in members.items():
                    oof.setdefault(member, np.zeros((len(y), 9)))[wells == well] = proba
        result = {m: summary(y, p.argmax(1) + 1) for m, p in oof.items()}
        final = oof["Ensemble + HMM"]
        correct = final.argmax(1) + 1 == y
        result["ci95"] = block_bootstrap_ci(correct, wells)
        result["per_well"] = by_well(correct, wells)
        result["against_v1"] = paired_wells(result["per_well"], v1_wells)
        result["against_members"] = {
            m: paired_wells(result["per_well"], by_well(oof[m].argmax(1) + 1 == y, wells))
            for m in ("ExtraTrees", "XGBoost", "1D-CNN", "Ensemble")
        }
        result["temperature"] = fit_temperature(final, y)
        report[f"{name}_unseen_wells"] = result
        oof_store[name] = final
    REPORT_DIR.mkdir(exist_ok=True)

    if args.blind:
        blind = load_blind()
        labelled = blind["Facies"].notna().to_numpy()
        y_blind = blind["Facies"].to_numpy()[labelled].astype(int)
        w_blind = blind["Well"].to_numpy()[labelled]
        report["trivial_blind"] = {
            name: summary(y_blind, p[labelled])
            for name, p in trivial_predictions(train, blind).items()
        }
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
            result["per_well"] = by_well(correct, w_blind)
            result["ece"] = expected_calibration_error(confidence, correct)
            result["ece_per_well"] = {
                str(w): expected_calibration_error(confidence[w_blind == w], correct[w_blind == w])
                for w in dict.fromkeys(w_blind)
            }
            result["accuracy_at_coverage"] = {
                f"{c}%": float(correct[order[: int(len(order) * c / 100)]].mean())
                for c in (25, 50, 75, 100)
            }
            result["samples"] = int(labelled.sum())
            report[f"{name}_blind"] = result
            oof_store[f"{name}_blind"] = proba
        oof_store["blind_well"] = w_blind.astype("U")
        oof_store["blind_depth"] = blind["Depth"].to_numpy()[labelled]

    np.savez_compressed(REPORT_DIR / "predictions.npz", **oof_store)
    (REPORT_DIR / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
