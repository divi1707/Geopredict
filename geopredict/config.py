"""Shared constants: curves, facies and model settings."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

LOGS = ["GR", "ILD_log10", "DeltaPHI", "PHIND", "PE"]
GEO = ["NM_M", "RELPOS"]
N_CLASSES = 9
STEP_FT = 0.5  # sampling interval of the training data

# Recruit F9 is a pseudo-well. All 80 of its rows are copies of bafflestone samples in real wells,
# six of them in the blind well STUART, so keeping it leaks test answers into training.
PSEUDO_WELL = "Recruit F9"

FACIES = {
    1: ("SS", "Nonmarine sandstone", "#F4D03F"),
    2: ("CSiS", "Nonmarine coarse siltstone", "#F5A623"),
    3: ("FSiS", "Nonmarine fine siltstone", "#C8641B"),
    4: ("SiSh", "Marine siltstone and shale", "#7B4B2A"),
    5: ("MS", "Mudstone", "#1B4F72"),
    6: ("WS", "Wackestone", "#3498DB"),
    7: ("D", "Dolomite", "#A9CCE3"),
    8: ("PS", "Packstone-grainstone", "#9B59B6"),
    9: ("BS", "Phylloid-algal bafflestone", "#1E8449"),
}

# Facies that grade into one another, as defined in the SEG 2016 contest (Hall, 2016).
ADJACENT = {
    1: {2}, 2: {1, 3}, 3: {2}, 4: {5}, 5: {4, 6},
    6: {5, 7, 8}, 7: {6, 8}, 8: {6, 7, 9}, 9: {7, 8},
}

# Chosen by leave-one-well-out cross-validation on the training wells only.
TREE_WEIGHT = 0.25        # remaining weight goes to the CNN
TRANSITION_WEIGHT = 0.35  # strength of the bed-succession prior when decoding
CNN_SEEDS = 5
