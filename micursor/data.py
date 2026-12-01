"""Loading BCI Competition IV 2a (BNCI 2014-001 .mat format) and building windows."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import scipy.io as sio

from . import config as C
from .filters import causal_filter, design_bandpass


@dataclass
class Run:
    eeg: np.ndarray            # (n_samples, 22) float64, microvolts
    trial_onsets: np.ndarray   # (n_trials,) 0-based sample index of trial start (fixation)
    labels: np.ndarray         # (n_trials,) 1..4 (left, right, feet, tongue)
    artifacts: np.ndarray      # (n_trials,) bool, expert-flagged artifact trials

    @property
    def cue_samples(self) -> np.ndarray:
        return self.trial_onsets + int(C.CUE_OFFSET_S * C.FS)


@dataclass
class Session:
    subject: int
    session: str  # "T" (training day) or "E" (evaluation day)
    runs: list[Run] = field(default_factory=list)

    @property
    def n_trials(self) -> int:
        return sum(len(r.labels) for r in self.runs)

    def concatenated(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """All MI runs back to back, as they are streamed: (eeg, cue_samples, labels)."""
        eeg, cues, labels, offset = [], [], [], 0
        for r in self.runs:
            eeg.append(r.eeg)
            cues.append(r.cue_samples + offset)
            labels.append(r.labels)
            offset += r.eeg.shape[0]
        return np.concatenate(eeg), np.concatenate(cues), np.concatenate(labels)


def load_session(subject: int, session: str, data_dir: Path | None = None) -> Session:
    path = Path(data_dir or C.DATA_DIR) / f"A0{subject}{session}.mat"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found - see README for download instructions")
    mat = sio.loadmat(path, struct_as_record=False, squeeze_me=True)
    out = Session(subject=subject, session=session)
    for r in np.atleast_1d(mat["data"]):
        trials = np.atleast_1d(r.trial).astype(np.int64)
        if trials.size == 0:  # EOG calibration runs (eyes open/closed/movements)
            continue
        X = np.asarray(r.X, dtype=np.float64)
        out.runs.append(Run(
            eeg=X[:, : C.N_EEG],
            trial_onsets=trials - 1,  # MATLAB 1-based -> 0-based
            labels=np.atleast_1d(r.y).astype(np.int64),
            artifacts=np.atleast_1d(r.artifacts).astype(bool),
        ))
    return out


def windows_at(x_filt: np.ndarray, end_samples: np.ndarray, win: int = C.WINDOW) -> np.ndarray:
    """Stack windows x[end-win:end] -> (n, n_channels, win). x_filt is (n_samples, n_channels)."""
    idx = end_samples[:, None] + np.arange(-win, 0)[None, :]
    if idx.min() < 0 or idx.max() >= x_filt.shape[0]:
        raise IndexError("window outside recording")
    return np.ascontiguousarray(x_filt[idx].transpose(0, 2, 1))


def make_crops(
    session: Session,
    band: tuple[float, float],
    include_rest: bool,
    mi_ends_s=C.MI_CROP_ENDS_S,
    rest_ends_s=C.REST_CROP_ENDS_S,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Training crops. Returns X (n, 22, win), y (class index, 0=rest), groups (trial id)."""
    sos = design_bandpass(*band, C.FS)
    Xs, ys, gs, trial_base = [], [], [], 0
    for run in session.runs:
        xf = causal_filter(run.eeg, sos)
        cues = run.cue_samples
        n = len(cues)
        tid = trial_base + np.arange(n)
        for off in mi_ends_s:
            Xs.append(windows_at(xf, cues + int(round(off * C.FS))))
            ys.append(run.labels)
            gs.append(tid)
        if include_rest:
            for off in rest_ends_s:
                Xs.append(windows_at(xf, cues + int(round(off * C.FS))))
                ys.append(np.zeros(n, dtype=np.int64))
                gs.append(tid)
        trial_base += n
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(gs)


def make_eval_windows(
    session: Session, band: tuple[float, float], end_s: float = C.EVAL_WINDOW_END_S
) -> tuple[np.ndarray, np.ndarray]:
    """One window per trial ending `end_s` after the cue (default [cue+0.5, cue+2.5])."""
    sos = design_bandpass(*band, C.FS)
    Xs, ys = [], []
    for run in session.runs:
        xf = causal_filter(run.eeg, sos)
        Xs.append(windows_at(xf, run.cue_samples + int(round(end_s * C.FS))))
        ys.append(run.labels)
    return np.concatenate(Xs), np.concatenate(ys)


def iter_time_resolved(session: Session, band: tuple[float, float], ends_s):
    """Yield (end_s, X (n_trials, 22, win)) for windows ending `end_s` after each cue."""
    sos = design_bandpass(*band, C.FS)
    filt = [causal_filter(r.eeg, sos) for r in session.runs]
    for t in ends_s:
        yield t, np.concatenate([
            windows_at(xf, r.cue_samples + int(round(t * C.FS))) for xf, r in zip(filt, session.runs)
        ])
