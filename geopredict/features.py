"""Feature engineering. Everything is computed within a well, so no well sees another."""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from .config import GEO, LOGS


class PEImputer:
    """Estimate missing photoelectric logs from the other curves.

    Three of the ten training wells have no PE log. Filling them with one constant would hand
    the model a fake "which well is this" signal, so PE is regressed from the other logs.
    """

    def __init__(self, use_geo: bool):
        self.inputs = [c for c in LOGS if c != "PE"] + (GEO if use_geo else [])
        self.model = ExtraTreesRegressor(200, min_samples_leaf=5, random_state=0)

    def fit(self, df: pd.DataFrame) -> "PEImputer":
        known = df["PE"].notna()
        self.model.fit(df.loc[known, self.inputs], df.loc[known, "PE"])
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        missing = df["PE"].isna()
        if missing.any():
            df.loc[missing, "PE"] = self.model.predict(df.loc[missing, self.inputs])
        return df


def _by_well(df: pd.DataFrame, func) -> pd.DataFrame:
    parts = []
    for _, well in df.groupby("Well", sort=False):
        out = func(well.reset_index(drop=True))
        out.index = well.index
        parts.append(out)
    return pd.concat(parts).loc[df.index]


def _tree_features(well: pd.DataFrame, use_geo: bool) -> pd.DataFrame:
    base = well[LOGS].copy()
    base["GR"] = base["GR"].clip(0, 250)
    base["DPHI"] = base["PHIND"] - base["DeltaPHI"] / 2
    base["NPHI"] = base["PHIND"] + base["DeltaPHI"] / 2
    base["GR_PHIND"] = base["GR"] / (base["PHIND"].clip(lower=0) + 1)

    out = {}
    for name, curve in base.items():
        out[name] = curve
        out[f"{name}_above"] = curve.shift(1).bfill()
        out[f"{name}_below"] = curve.shift(-1).ffill()
        out[f"{name}_grad"] = curve.diff().fillna(0)

    if use_geo:
        marine = well["NM_M"]
        interval = (marine != marine.shift()).cumsum()
        groups = marine.groupby(interval)
        from_top, size = groups.cumcount(), groups.transform("size")
        out["NM_M"], out["RELPOS"] = marine, well["RELPOS"]
        for k in (1, 2):
            out[f"NM_M_above{k}"] = marine.shift(k).bfill()
            out[f"NM_M_below{k}"] = marine.shift(-k).ffill()
        out["interval_from_top"] = from_top
        out["interval_from_base"] = size - 1 - from_top
        out["interval_size"] = size
        out["interval_GR"] = base["GR"].groupby(interval).transform("mean")
        out["interval_PHIND"] = base["PHIND"].groupby(interval).transform("mean")
    return pd.DataFrame(out)


def tree_features(df: pd.DataFrame, use_geo: bool) -> pd.DataFrame:
    """Curves, their neighbours half a foot either side, gradients and interval position."""
    return _by_well(df, lambda well: _tree_features(well, use_geo))


def _cnn_features(well: pd.DataFrame, use_geo: bool) -> pd.DataFrame:
    logs = well[LOGS].copy()
    logs["GR"] = logs["GR"].clip(0, 200)
    logs["PHIND"] = logs["PHIND"].clip(0, 45)
    logs["DeltaPHI"] = logs["DeltaPHI"].clip(-15, 20)
    out = logs.copy()
    if use_geo:
        out[GEO] = well[GEO]
    # The same logs relative to this well, which cancels tool calibration offsets.
    for name in LOGS[:-1]:
        curve = logs[name]
        spread = curve.quantile(0.9) - curve.quantile(0.1)
        out[f"{name}_rel"] = (curve - curve.median()) / (spread + 1e-3)
    return out.astype(np.float64)


def cnn_features(df: pd.DataFrame, use_geo: bool) -> pd.DataFrame:
    return _by_well(df, lambda well: _cnn_features(well, use_geo))
