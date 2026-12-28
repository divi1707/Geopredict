"""Download and load the SEG 2016 facies contest data.

The data are fetched from the SEG repository rather than redistributed here, because the
contest organisers did not release them under an open licence.
"""

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

from .config import DATA_DIR

BASE_URL = "https://raw.githubusercontent.com/seg/2016-ml-contest/master/"
FILES = {
    "facies_vectors.csv": "83fd9d15bbab3aed0c1dca20e7c7d2befedd110b04ee21f8c790ac03d70aa70b",
    "validation_data_nofacies.csv": "c03ad96bfa3c8b23ffff261ed8affa73b14cb5513e938d1f1168c30a983f5360",
    "blind_stuart_crawford_core_facies.csv": "025e228cd4b5aee50225ec91822929924acebbaf2d9e18fff202bf4c5f64e1fe",
}


def fetch(name: str) -> Path:
    """Return a local path to a contest file, downloading and verifying it if needed."""
    path = DATA_DIR / name
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        with urllib.request.urlopen(BASE_URL + name, timeout=30) as response:
            content = response.read()
        if hashlib.sha256(content).hexdigest() != FILES[name]:
            raise ValueError(f"{name} does not match the expected checksum")
        path.write_bytes(content)
    return path


def load_training() -> pd.DataFrame:
    return pd.read_csv(fetch("facies_vectors.csv")).rename(columns={"Well Name": "Well"})


def load_blind() -> pd.DataFrame:
    """STUART and CRAWFORD logs, joined by depth to the core labels released after the contest.

    ``Facies`` is missing where no core label exists. Nine samples carry code 11 (marine
    sandstone), which is not one of the nine training classes, so no model can get them right.
    """
    logs = pd.read_csv(fetch("validation_data_nofacies.csv")).rename(columns={"Well Name": "Well"})
    core = pd.read_csv(fetch("blind_stuart_crawford_core_facies.csv")).rename(
        columns={"WellName": "Well", "Depth.ft": "Depth", "LithCode": "Facies"}
    )
    return logs.merge(core[["Well", "Depth", "Facies"]], on=["Well", "Depth"], how="left")
