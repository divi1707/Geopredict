"""Turn a vendor LAS file into the units, curves and sampling the models were trained on."""

import io
import re
from dataclasses import dataclass, field

import lasio
import numpy as np
import pandas as pd

from .config import STEP_FT

# In order of preference. Matching ignores case.
ALIASES = {
    "GR": ["GR", "GRGC", "GGCE", "SGR", "HGR", "ECGR", "EHGR", "GAMMA", "GAM"],
    "RES": ["ILD", "RILD", "AT90", "AHT90", "AF90", "RT90", "HRLT", "RLA5", "LLD", "RLLD", "RTAO",
            "RT", "RDEEP", "RESD", "HDRS", "R85O"],
    "NPHI": ["NPHI", "CNPOR", "TNPH", "NPOR", "CNLS", "CNCF", "NPHZ", "HNPO", "CNC"],
    "DPHI": ["DPHI", "DPOR", "DPHZ", "DPHB", "PORZ", "DPRL"],
    "RHOB": ["RHOB", "RHOZ", "ZDEN", "DEN", "DENS"],
    "PE": ["PE", "PEF", "PEFZ", "PDPE", "PEFA"],
}
LABELS = {
    "GR": "gamma ray", "RES": "deep resistivity", "NPHI": "neutron porosity",
    "DPHI": "density porosity", "RHOB": "bulk density", "PE": "photoelectric factor",
}
# Curves that already come in the contest's own form.
CONTEST = ["ILD_log10", "DeltaPHI", "PHIND"]

# Readings outside these limits are tool or null-value artefacts, not rock.
PHYSICAL_LIMITS = {
    "GR": (0, 600), "RES": (0.05, 1e4), "NPHI": (-15, 80), "DPHI": (-15, 80),
    "RHOB": (1.3, 3.2), "PE": (0.5, 12),
}
CONTEST_LIMITS = {"ILD_log10": (-1.3, 4), "DeltaPHI": (-50, 60), "PHIND": (-15, 80)}
# Null markers that files often use without declaring them.
NULLS = [-999, -999.25, -9999, -9999.25, -99999]
FEET_PER_UNIT = {
    **dict.fromkeys(["F", "FT", "FEET", "FOOT"], 1.0),
    **dict.fromkeys(["M", "MT", "MTR", "METER", "METERS", "METRE", "METRES"], 1 / 0.3048),
    **dict.fromkeys([".1IN", "0.1IN", "0.1 IN"], 1 / 120),
}
MAX_DEPTH_FT = 45_000  # deeper than any well ever drilled
LIMESTONE_DENSITY, FLUID_DENSITY = 2.71, 1.0
MAX_GAP_FT = 2.0


class UnusableLog(ValueError):
    """The file lacks measurements the model cannot do without."""


@dataclass
class WellLog:
    name: str
    data: pd.DataFrame
    curves: dict[str, str]
    notes: list[str] = field(default_factory=list)

    @property
    def has_geology(self) -> bool:
        return {"NM_M", "RELPOS"} <= set(self.data)


def read_las(content: bytes) -> tuple[pd.DataFrame, dict[str, str], str]:
    """Return curves with a Depth column, their units, and the well name."""
    las = lasio.read(io.StringIO(content.decode("utf-8", errors="ignore")))
    df = las.df().reset_index()
    df = df.rename(columns={df.columns[0]: "Depth"}).apply(pd.to_numeric, errors="coerce")
    logs = df.columns[1:]
    df[logs] = df[logs].replace(NULLS, np.nan)
    units = {curve.mnemonic: (curve.unit or "").upper() for curve in las.curves}
    units["Depth"] = (las.curves[0].unit or "").upper()
    name = str(las.well.WELL.value).strip() if "WELL" in las.well else ""
    return df, units, name or "Unnamed well"


def detect_curves(columns) -> dict[str, str]:
    """Match each measurement to the best available mnemonic."""
    # lasio renames repeated curves to GR:1, GR:2. Take the first.
    by_upper = {re.sub(r":\d+$", "", str(c).upper()): c for c in reversed(list(columns))}
    found = {}
    for role, names in ALIASES.items():
        match = next((by_upper[n] for n in names if n in by_upper), None)
        if match is not None:
            found[role] = match
    return found


def _depth_feet(depth: pd.Series, unit: str) -> tuple[pd.Series, list[str]]:
    notes = []
    if not unit:
        # Metric files are usually sampled at 0.1524 m, which is half a foot.
        step = depth.sort_values().diff().median()
        metric = any(abs(step - s) < 1e-3 for s in (0.1524, 0.0762, 0.3048))
        unit = "M" if metric else "FT"
        notes.append(f"Depth has no unit, so {'metres' if metric else 'feet'} are assumed.")
    if unit not in FEET_PER_UNIT:
        raise UnusableLog(f"The depth unit {unit!r} is not recognised. Use feet or metres.")
    feet = depth * FEET_PER_UNIT[unit]
    if FEET_PER_UNIT[unit] != 1:
        notes.append("Depth converted to feet.")
    valid = feet.between(0, MAX_DEPTH_FT)
    if (~valid & depth.notna()).any():
        notes.append("Samples with impossible depths were dropped.")
    return feet.where(valid), notes


def _porosity_percent(curve: pd.Series, unit: str) -> tuple[pd.Series, list[str]]:
    """Convert to percent by magnitude, because unit labels are often wrong."""
    fraction = curve.where(curve.abs() <= 100).abs().quantile(0.9) < 1.0
    labelled_percent = unit in {"PU", "%", "PERCENT"}
    labelled_fraction = unit in {"V/V", "DECP", "DEC", "M3/M3", "FT3/FT3"}
    if fraction:
        note = "Porosity converted from fractions to percent."
        if labelled_percent:
            note = f"Porosity is labelled {unit} but holds fractions, so it was converted."
        return curve * 100, [note]
    if labelled_fraction:
        return curve, [f"Porosity is labelled {unit} but already holds percent."]
    return curve, []


def _limit(curve: pd.Series, role: str) -> pd.Series:
    low, high = (PHYSICAL_LIMITS | CONTEST_LIMITS)[role]
    return curve.where(curve.between(low, high))


def _resample(df: pd.DataFrame) -> pd.DataFrame:
    """Average or interpolate to 0.5 ft and bridge gaps no longer than 2 ft."""
    df = df.dropna(subset=["Depth"]).sort_values("Depth")
    bins = (df["Depth"] / STEP_FT).round().astype(int)
    df = df.drop(columns="Depth").groupby(bins).mean()
    df = df.reindex(range(df.index.min(), df.index.max() + 1))
    df = df.interpolate(limit=int(MAX_GAP_FT / STEP_FT), limit_area="inside")
    df.insert(0, "Depth", df.index * STEP_FT)
    return df.reset_index(drop=True)


def standardise(
    df: pd.DataFrame, units: dict[str, str], curves: dict[str, str], name: str = "Well"
) -> WellLog:
    """Convert raw curves to GR, log10 resistivity, DeltaPHI, PHIND and PE at 0.5 ft."""
    depth, notes = _depth_feet(df["Depth"], units.get("Depth", ""))
    out = pd.DataFrame({"Depth": depth})

    contest = {c.upper(): c for c in df.columns}
    direct = all(c.upper() in contest for c in CONTEST)
    needed = ["GR"] if direct else ["GR", "RES", "NPHI"]
    missing = [LABELS[r] for r in needed if r not in curves]
    if not direct and "DPHI" not in curves and "RHOB" not in curves:
        missing.append("density porosity or bulk density")
    if missing:
        raise UnusableLog(
            f"This file has no {', no '.join(missing)}. The model needs gamma ray, deep "
            "resistivity, neutron and density, so no prediction is made."
        )

    out["GR"] = _limit(df[curves["GR"]], "GR")
    if direct:
        for curve in CONTEST:
            out[curve] = _limit(df[contest[curve.upper()]], curve)
    else:
        out["ILD_log10"] = np.log10(_limit(df[curves["RES"]], "RES"))
        neutron, changes = _porosity_percent(df[curves["NPHI"]], units.get(curves["NPHI"], ""))
        if "DPHI" in curves:
            density, more = _porosity_percent(df[curves["DPHI"]], units.get(curves["DPHI"], ""))
            changes += more
        else:
            rhob = df[curves["RHOB"]]
            if rhob.where(rhob > 0).median() > 1000:
                rhob = rhob / 1000
                notes.append("Bulk density converted from kg/m3 to g/cc.")
            rhob = _limit(rhob, "RHOB")
            density = 100 * (LIMESTONE_DENSITY - rhob) / (LIMESTONE_DENSITY - FLUID_DENSITY)
            notes.append("Density porosity computed from bulk density with a limestone matrix.")
        notes += dict.fromkeys(changes)
        neutron, density = _limit(neutron, "NPHI"), _limit(density, "DPHI")
        out["DeltaPHI"] = neutron - density
        out["PHIND"] = (neutron + density) / 2
    out["PE"] = _limit(df[curves["PE"]], "PE") if "PE" in curves else np.nan
    if out["PE"].isna().all():
        notes.append("No photoelectric log, so it is estimated from the other curves.")

    if out["Depth"].notna().sum() < 20:
        raise UnusableLog("This file has fewer than 20 samples with a valid depth.")
    out = _resample(out)
    # Geology and core labels are categories, so take the nearest value instead of averaging.
    extras = [c for c in ("NM_M", "RELPOS", "FACIES") if c in contest]
    if extras:
        # Use the converted depths, or a metric file would get its geology from the wrong place.
        source = df[[contest[c] for c in extras]].copy()
        source.insert(0, "Depth", depth)
        source = source.dropna(subset=["Depth"])
        source.columns = ["Depth"] + ["Facies" if c == "FACIES" else c for c in extras]
        source["Depth"] = source["Depth"].astype(float)
        out = pd.merge_asof(
            out, source.sort_values("Depth"), on="Depth", direction="nearest", tolerance=STEP_FT
        )

    required = ["GR", "ILD_log10", "DeltaPHI", "PHIND"]
    if {"NM_M", "RELPOS"} <= set(out) and out[["NM_M", "RELPOS"]].notna().any().all():
        required += ["NM_M", "RELPOS"]
    else:
        out = out.drop(columns=["NM_M", "RELPOS"], errors="ignore")
    complete = out[required].notna().all(axis=1)
    if complete.sum() < 20:
        empty = [c for c in required if out[c].notna().sum() < 20]
        reason = f" {', '.join(empty)} has almost no usable readings." if empty else ""
        raise UnusableLog(
            "Fewer than 10 ft of this well have all the required curves with plausible values."
            + reason
        )
    out = out[complete].reset_index(drop=True)
    out.insert(0, "Well", name)
    return WellLog(name, out, curves, notes)
