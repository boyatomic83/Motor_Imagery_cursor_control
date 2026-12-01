"""Center-out cursor task driven by decoded velocity and the recording's cue markers.

All timing uses *data time* (EEG sample timestamps), never wall-clock frame times, so a
run is fully deterministic: the real-time UI and the offline replay score identically.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import config as C


@dataclass
class TrialResult:
    target: str
    outcome: str              # "hit" | "wrong" | "timeout"
    selected: str | None
    time_s: float             # cue -> selection (or the full imagery period on timeout)
    path: list = field(default_factory=list)


class CenterOutTask:
    """Four targets around the centre; the cued target is the one the subject imagined.

    Phases: "wait" (before first trial) -> "fixation" (trial start, cursor reset to the
    centre, live but unscored) -> "active" (cue..cue+4 s; reaching a target selects it)
    -> "feedback" (cursor frozen until the next trial).
    """

    def __init__(self, speed: float = 250.0, target_dist: float = 250.0, target_radius: float = 60.0,
                 arena_radius: float = 330.0, deadzone: float = 0.05):
        self.speed = speed                  # px/s at |velocity| = 1
        self.target_dist = target_dist
        self.target_radius = target_radius
        self.arena_radius = arena_radius
        self.deadzone = deadzone
        self.targets = {c: np.array(C.DIRECTIONS[c]) * target_dist for c in C.MI_CLASSES}
        self.pos = np.zeros(2)
        self.phase = "wait"
        self.target: str | None = None
        self.t_cue = None
        self.last_ts = None
        self.pending: list[tuple[float, str, str | None]] = []
        self.results: list[TrialResult] = []
        self._path: list = []
        self.fixation_excursions: list[float] = []   # max |pos| during each fixation period
        self._fix_max = 0.0
        self.last_event: tuple[str, float] | None = None  # for UI feedback flashes

    # -- inputs ----------------------------------------------------------------------
    def add_marker(self, ts: float, kind: str, cls: str | None = None) -> None:
        """kind: "trial_start" or "cue" (cls = cued class). Applied in data-time order."""
        self.pending.append((ts, kind, cls))
        self.pending.sort(key=lambda m: m[0])

    def step(self, src_ts: float, velocity: np.ndarray) -> None:
        """Advance to data time src_ts using the decoder's latest velocity."""
        while self.pending and self.pending[0][0] <= src_ts:
            ts, kind, cls = self.pending.pop(0)
            self._advance_to(ts, None)
            self._apply_marker(ts, kind, cls)
        self._advance_to(src_ts, velocity)

    # -- internals -------------------------------------------------------------------
    def _apply_marker(self, ts, kind, cls):
        if kind == "trial_start":
            self._finish_if_active(ts)
            if self.phase == "fixation":
                self.fixation_excursions.append(self._fix_max)
            self.phase, self.target, self.pos = "fixation", None, np.zeros(2)
            self._fix_max = 0.0
        elif kind == "cue" and cls in self.targets:
            if self.phase == "fixation":
                self.fixation_excursions.append(self._fix_max)
            self.phase, self.target, self.t_cue = "active", cls, ts
            self.pos = np.zeros(2)  # every reach starts from the centre
            self._path = [(0.0, 0.0, 0.0)]

    def _advance_to(self, ts: float, velocity):
        if self.last_ts is None:
            self.last_ts = ts
            return
        dt = max(0.0, ts - self.last_ts)
        self.last_ts = ts
        if self.phase == "active" and ts - self.t_cue >= C.MI_DURATION_S:
            self._finish("timeout", None, C.MI_DURATION_S)
        if velocity is None or self.phase not in ("fixation", "active"):
            return
        v = np.asarray(velocity, dtype=float)
        if np.hypot(*v) < self.deadzone:
            v = np.zeros(2)
        self.pos = self.pos + v * self.speed * dt
        r = np.hypot(*self.pos)
        if r > self.arena_radius:
            self.pos *= self.arena_radius / r
        if self.phase == "fixation":
            self._fix_max = max(self._fix_max, float(np.hypot(*self.pos)))
        elif self.phase == "active":
            t = ts - self.t_cue
            self._path.append((t, *self.pos))
            for c, tp in self.targets.items():
                if np.hypot(*(self.pos - tp)) <= self.target_radius:
                    self._finish("hit" if c == self.target else "wrong", c, t)
                    break

    def _finish_if_active(self, ts):
        if self.phase == "active":
            self._finish("timeout", None, C.MI_DURATION_S)

    def _finish(self, outcome, selected, t):
        self.results.append(TrialResult(self.target, outcome, selected, float(t), self._path))
        self.last_event = (outcome, self.last_ts)
        self.phase = "feedback"

    # -- metrics ---------------------------------------------------------------------
    def summary(self) -> dict:
        n = len(self.results)
        if n == 0:
            return dict(n=0)
        out = [r.outcome for r in self.results]
        hit = out.count("hit") / n
        sel_time = float(np.mean([r.time_s for r in self.results]))
        hits = [r.time_s for r in self.results if r.outcome == "hit"]
        bits = wolpaw_bits(hit, 4)
        return dict(
            n=n, hit_rate=hit, wrong_rate=out.count("wrong") / n, timeout_rate=out.count("timeout") / n,
            mean_time_to_hit_s=float(np.mean(hits)) if hits else math.nan,
            mean_selection_time_s=sel_time, bits_per_selection=bits,
            bits_per_min=bits * 60.0 / sel_time,
            fixation_excursion_px_median=float(np.median(self.fixation_excursions)) if self.fixation_excursions else math.nan,
        )


def wolpaw_bits(p: float, n: int) -> float:
    """Wolpaw information transfer rate per selection (bits), floored at 0 below chance."""
    if p <= 1.0 / n:
        return 0.0
    if p >= 1.0:
        return math.log2(n)
    return math.log2(n) + p * math.log2(p) + (1 - p) * math.log2((1 - p) / (n - 1))
