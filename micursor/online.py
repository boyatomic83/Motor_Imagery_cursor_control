"""Transport-agnostic real-time decoder: chunks in, smoothed intent + velocity out.

The LSL node (decoder_node.py) and the offline replay (simulate.py) both use this
class, so what is evaluated offline is exactly what runs live.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from . import config as C
from .filters import StreamingFilter, design_bandpass
from .models import MIDecoder

_DIRS = np.array([C.DIRECTIONS[c] for c in C.CLASSES])  # (5, 2)


@dataclass
class DecoderOutput:
    src_ts: float          # timestamp of the newest EEG sample inside the decoded window
    probs: np.ndarray      # raw posterior, (5,) in config.CLASSES order
    smoothed: np.ndarray   # exponentially smoothed posterior, (5,)
    velocity: np.ndarray   # (2,) in [-1, 1], screen coordinates (+y down)
    compute_s: float       # filter + feature extraction + classification time


def control_velocity(p: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """Probability-weighted direction. gamma > 1 sharpens the posterior first, so a
    dominant class drives the cursor while a split posterior moves it less."""
    if gamma != 1.0:
        q = p ** gamma
        p = q / q.sum(-1, keepdims=True)
    return p @ _DIRS


class OnlineDecoder:
    """Causal sliding-window decoder.

    Every incoming chunk is band-passed with a stateful IIR filter (identical to the
    filter used to build the training set), appended to a ring buffer holding the last
    `decoder.window` samples, and the window is classified. Posteriors are smoothed with
    an exponential moving average (time constant `tau_s`) and mapped to a velocity as the
    probability-weighted sum of class directions, so uncertain or idle states produce
    little motion (see control_velocity). With a 4-class model the rest probability is 0.
    """

    def __init__(self, decoder: MIDecoder, tau_s: float = 0.3, gamma: float = 1.0, min_step: int = 1):
        self.decoder = decoder
        self.tau_s = tau_s
        self.gamma = gamma
        self.min_step = min_step  # decode at most once per this many new samples
        self.n_ch = C.N_EEG
        self.filter = StreamingFilter(design_bandpass(*decoder.band, decoder.fs), self.n_ch)
        self._cols = np.array([C.CLASSES.index(c) for c in decoder.classes])
        self.reset()

    def reset(self) -> None:
        self.filter.reset()
        self.buf = np.zeros((self.decoder.window, self.n_ch))
        self.n_seen = 0
        self._since_last = 0
        self.smoothed = None
        self.n_skipped = 0
        self._invalid_until = 0

    @property
    def ready(self) -> bool:
        return self.n_seen >= self.decoder.window

    def push(self, chunk: np.ndarray, timestamps: np.ndarray) -> DecoderOutput | None:
        """chunk: (n, 22) microvolts, timestamps: (n,). Returns an output once the buffer is full."""
        t0 = time.perf_counter()
        chunk = np.asarray(chunk, dtype=np.float64)
        n = chunk.shape[0]
        if n == 0:
            return None
        bad = ~np.isfinite(chunk)
        if bad.any():
            # Dropped samples (NaN/inf) would poison the IIR state forever: zero them and
            # refuse to decode until they have left the window.
            chunk = np.where(bad, 0.0, chunk)
            self._invalid_until = self.n_seen + n + self.decoder.window
        y = self.filter.process(chunk)
        w = self.decoder.window
        if n >= w:
            self.buf = y[-w:].copy()
        else:
            self.buf = np.concatenate([self.buf[n:], y])
        self.n_seen += n
        self._since_last += n
        if not self.ready or self._since_last < self.min_step:
            return None
        if self.n_seen < self._invalid_until or self.buf.std(0).min() < 1e-6:
            # Dropout or flat channel (disconnected electrode): the covariance would be
            # singular. Hold the previous output instead of emitting garbage.
            self.n_skipped += 1
            return None

        p_model = self.decoder.predict_proba(self.buf.T[None])[0]
        probs = np.zeros(len(C.CLASSES))
        probs[self._cols] = p_model
        dt = self._since_last / self.decoder.fs
        self._since_last = 0
        if self.smoothed is None:
            self.smoothed = probs.copy()
        else:
            a = 1.0 - np.exp(-dt / self.tau_s) if self.tau_s > 0 else 1.0
            self.smoothed = (1 - a) * self.smoothed + a * probs
        velocity = control_velocity(self.smoothed, self.gamma)
        return DecoderOutput(
            src_ts=float(timestamps[-1]), probs=probs, smoothed=self.smoothed.copy(),
            velocity=velocity, compute_s=time.perf_counter() - t0,
        )
