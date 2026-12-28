"""Turn a vendor LAS file into the units, curves and sampling the models were trained on."""

import io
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
    units = {curve.mnemonic: (curve.unit or "").upper() for curve in las.curves}
    units["Depth"] = (las.curves[0].unit or "").upper()
    name = str(las.well.WELL.value).strip() if "WELL" in las.well else ""
    return df, units, name or "Unnamed well"


def detect_curves(columns) -> dict[str, str]:
    """Match each measurement to the best available mnemonic."""
    by_upper = {str(c).upper(): c for c in reversed(list(columns))}
    found = {}
    for role, names in ALIASES.items():
        match = next((by_upper[n] for n in names if n in by_upper), None)
        if match is not None:
            found[role] = match
    return found


def _porosity_percent(curve: pd.Series, unit: str) -> tuple[pd.Series, bool]:
    fraction = unit in {"V/V", "DECP", "DEC", "M3/M3", "FT3/FT3"}
    if not fraction and unit not in {"PU", "%", "PERCENT"}:
        fraction = curve.abs().quantile(0.9) < 1.0
    return (curve * 100, True) if fraction else (curve, False)


def _limit(curve: pd.Series, role: str) -> pd.Series:
    low, high = PHYSICAL_LIMITS[role]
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
    notes = []
    out = pd.DataFrame({"Depth": df["Depth"]})
    if units.get("Depth", "") in {"M", "METER", "METRE", "METERS", "METRES"}:
        out["Depth"] = out["Depth"] / 0.3048
        notes.append("Depth converted from metres to feet.")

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
            out[curve] = df[contest[curve.upper()]]
    else:
        out["ILD_log10"] = np.log10(_limit(df[curves["RES"]], "RES"))
        neutron, changed = _porosity_percent(df[curves["NPHI"]], units.get(curves["NPHI"], ""))
        if "DPHI" in curves:
            density, also = _porosity_percent(df[curves["DPHI"]], units.get(curves["DPHI"], ""))
            changed = changed or also
        else:
            rhob = _limit(df[curves["RHOB"]], "RHOB")
            density = 100 * (LIMESTONE_DENSITY - rhob) / (LIMESTONE_DENSITY - FLUID_DENSITY)
            notes.append("Density porosity computed from bulk density with a limestone matrix.")
        if changed:
            notes.append("Porosity converted from fractions to percent.")
        neutron, density = _limit(neutron, "NPHI"), _limit(density, "DPHI")
        out["DeltaPHI"] = neutron - density
        out["PHIND"] = (neutron + density) / 2
    out["PE"] = _limit(df[curves["PE"]], "PE") if "PE" in curves else np.nan
    if "PE" not in curves:
        notes.append("No photoelectric log, so it is estimated from the other curves.")

    out = _resample(out)
    # Geology and core labels are categories, so take the nearest value instead of averaging.
    extras = [c for c in ("NM_M", "RELPOS", "FACIES") if c in contest]
    if extras:
        source = df[["Depth"] + [contest[c] for c in extras]].dropna(subset=["Depth"])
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
        raise UnusableLog("Fewer than 10 ft of this well have all the required curves.")
    out = out[complete].reset_index(drop=True)
    out.insert(0, "Well", name)
    return WellLog(name, out, curves, notes)
