"""Constants for BCI Competition IV dataset 2a and the cursor-control mapping."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

FS = 250  # Hz
N_EEG = 22
EEG_CHANNELS = [
    "Fz", "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
    "P1", "Pz", "P2", "POz",
]
assert len(EEG_CHANNELS) == N_EEG

# Trial timeline (seconds relative to the trial-start marker):
#   0.0  fixation cross + beep
#   2.0  cue (arrow) appears for 1.25 s -> subject starts motor imagery
#   6.0  imagery ends, fixation cross disappears, 1.5-2.5 s break
CUE_OFFSET_S = 2.0
MI_DURATION_S = 4.0

# Class indices used everywhere in the package. 0 is the idle/"no intent" state.
CLASSES = ["rest", "left_hand", "right_hand", "feet", "tongue"]
MI_CLASSES = CLASSES[1:]
# Dataset labels 1..4 map directly onto CLASSES indices 1..4.
LABEL_NAMES = {i: c for i, c in enumerate(CLASSES)}

# Imagined movement -> 2-D cursor direction (screen coordinates, +y is down).
DIRECTIONS = {
    "rest": (0.0, 0.0),
    "left_hand": (-1.0, 0.0),
    "right_hand": (1.0, 0.0),
    "feet": (0.0, 1.0),
    "tongue": (0.0, -1.0),
}

# Decoder windowing
WINDOW_S = 2.0
WINDOW = int(WINDOW_S * FS)
# Training crops: window END times relative to the cue. MI crops start >= 0.5 s after
# the cue so the visual-evoked response to the arrow is excluded (it would be a
# cue-locked confound that does not exist in self-paced control).
MI_CROP_ENDS_S = (2.5, 2.75, 3.0, 3.25, 3.5, 3.75, 4.0)
# "Rest" crops come from the pre-cue fixation period (window ends at cue-0.5 s and cue).
REST_CROP_ENDS_S = (-0.5, 0.0)
# The standard single-window benchmark (comparable to the literature): [cue+0.5, cue+2.5].
EVAL_WINDOW_END_S = 2.5


def control_params() -> dict:
    """Cursor dynamics chosen on session T by `python -m micursor.tune` (fallback: defaults)."""
    import json
    p = RESULTS_DIR / "control_params.json"
    out = dict(tau=0.3, gamma=1.0, speed=250.0)
    if p.exists():
        best = json.loads(p.read_text())["best"]
        out.update({k: float(best[k]) for k in out})
    return out
