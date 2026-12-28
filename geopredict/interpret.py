"""Turn probabilities into tables a geologist can use."""

import numpy as np
import pandas as pd

from .config import FACIES, LOGS, STEP_FT
from .features import tree_features


def prediction_table(model, df: pd.DataFrame) -> pd.DataFrame:
    """Predicted facies, confidence, runner-up and domain flag for one well's samples."""
    proba = model.predict_proba(df)
    order = np.argsort(-proba, axis=1)
    out = df.copy()
    out["Predicted"] = order[:, 0] + 1
    out["Confidence"] = proba.max(axis=1)
    out["Runner_up"] = order[:, 1] + 1
    out["In_domain"] = model.domain.in_domain(df)
    for i in FACIES:
        out[f"P_{FACIES[i][0]}"] = proba[:, i - 1]
    return out


def beds(result: pd.DataFrame) -> pd.DataFrame:
    """Group consecutive samples with the same facies. A gap in depth also ends a bed."""
    changed = result["Predicted"].ne(result["Predicted"].shift())
    gap = result["Depth"].diff() > STEP_FT * 1.5
    groups = result.groupby((changed | gap).cumsum())
    table = groups.agg(
        Top_ft=("Depth", "min"), Base_ft=("Depth", "max"),
        Facies=("Predicted", "first"), Confidence=("Confidence", "mean"),
    )
    table["Base_ft"] += STEP_FT
    table["Thickness_ft"] = table["Base_ft"] - table["Top_ft"]
    table["Name"] = table["Facies"].map(lambda i: FACIES[i][1])
    columns = ["Top_ft", "Base_ft", "Thickness_ft", "Facies", "Name", "Confidence"]
    return table[columns].reset_index(drop=True)


def explain(model, df: pd.DataFrame, row: int, facies: int) -> pd.Series:
    """SHAP values of the XGBoost member for one sample, added up by input log.

    Positive values pushed the score of ``facies`` up. This explains one of the three models
    in the ensemble, not the ensemble itself.
    """
    import xgboost as xgb

    features = tree_features(model.imputer.transform(df), model.use_geo)
    sample = xgb.DMatrix(features.iloc[[row]].to_numpy())
    values = model.xgboost.get_booster().predict(sample, pred_contribs=True)
    values = values[0, facies - 1, :-1]

    def group(name: str) -> str:
        if name.startswith(("NM_M", "RELPOS", "interval")):
            return "Marine interval and position"
        if name.startswith(("DPHI", "NPHI", "DeltaPHI", "PHIND")):
            return "Neutron-density porosity"
        if name.startswith("GR"):
            return "Gamma ray"
        return "Resistivity" if name.startswith(LOGS[1]) else "Photoelectric factor"

    return pd.Series(values).groupby([group(c) for c in features]).sum().sort_values(key=np.abs)
