"""Teach the model new cored wells, and deploy the result only if it passes the gate.

    python scripts/add_wells.py my_wells.csv     # or .las files with a FACIES curve
    python scripts/add_wells.py --blind          # demonstration with STUART and CRAWFORD

A CSV needs Well, Depth, GR, ILD_log10, DeltaPHI, PHIND and Facies (1 to 9). PE is optional. NM_M
and RELPOS are needed to update the full model. Wells that pass are kept in data/added_<model>.csv,
so the next run builds on them.
"""

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from geopredict.config import DATA_DIR, GEO, MODEL_DIR, REPORT_DIR  # noqa: E402
from geopredict.data import load_blind, load_training  # noqa: E402
from geopredict.las_io import detect_curves, read_las, standardise  # noqa: E402
from geopredict.model import FaciesModel  # noqa: E402
from geopredict.update import RejectedWell, check_new_wells, compare  # noqa: E402


def known_wells(name: str) -> pd.DataFrame:
    """The training wells plus those added earlier, checked against the deployed model."""
    wells, added = load_training(), DATA_DIR / f"added_{name}.csv"
    if added.exists():
        wells = pd.concat([wells, pd.read_csv(added)], ignore_index=True)
    card = MODEL_DIR / "production" / f"{name}.json"
    if card.exists():
        lost = set(json.loads(card.read_text())["trained_on"]) - set(wells["Well"])
        if lost:
            sys.exit(
                f"The deployed {name} model learned from {', '.join(sorted(lost))}, but {added} "
                "does not have them. Restore that file, or delete models/production to start "
                "again from the nine training wells. For STUART and CRAWFORD, then run --blind."
            )
    return wells


def read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() == ".las":
        raw, units, name = read_las(path.read_bytes())
        return standardise(raw, units, detect_curves(raw.columns), name).data
    return pd.read_csv(path)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--blind", action="store_true", help="use STUART and CRAWFORD")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if bool(args.files) == args.blind:
        parser.error("give some files, or --blind")

    new = load_blind() if args.blind else pd.concat(map(read, args.files), ignore_index=True)
    names = ["logs_only"] + (["full"] if set(GEO) <= set(new) else [])
    known = {name: known_wells(name) for name in names}
    try:
        checked = {n: check_new_wells(new, old, use_geo=n == "full") for n, old in known.items()}
    except RejectedWell as error:
        sys.exit(f"Rejected: {error}")

    metrics = json.loads((REPORT_DIR / "metrics.json").read_text())
    report = {}
    for name, rows in checked.items():
        use_geo, old = name == "full", known[name]
        decision = compare(old, rows, use_geo, args.jobs)
        report[name] = decision.as_dict()
        print(f"{name}: {'promoted' if decision.promote else 'kept the old model'}. "
              f"{decision.reason}")
        if decision.promote:
            model = FaciesModel(use_geo, n_jobs=args.jobs)
            model.fit(pd.concat([old, rows], ignore_index=True))
            model.temperature = metrics[f"{name}_unseen_wells"]["temperature"]
            model.save(MODEL_DIR / "production" / f"{name}.joblib",
                       trained=str(date.today()), gate=decision.as_dict())
            added = pd.concat([old, rows], ignore_index=True)
            added = added[~added["Well"].isin(load_training()["Well"])]
            added.to_csv(DATA_DIR / f"added_{name}.csv", index=False)
    if args.blind:
        (REPORT_DIR / "update_demo.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
