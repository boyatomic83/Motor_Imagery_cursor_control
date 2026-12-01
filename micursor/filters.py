"""Causal IIR filtering that is bit-for-bit identical offline and online.

Training data is filtered with exactly the same causal filter (and the same initial
conditions) that the real-time decoder applies chunk-by-chunk, so there is no
filtfilt-vs-sosfilt train/test mismatch.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi


def design_bandpass(lo: float, hi: float, fs: float, order: int = 4) -> np.ndarray:
    return butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")


class StreamingFilter:
    """Stateful causal SOS filter for (n_samples, n_channels) chunks."""

    def __init__(self, sos: np.ndarray, n_channels: int):
        self.sos = np.asarray(sos, dtype=np.float64)
        self.n_channels = n_channels
        self._zi_unit = sosfilt_zi(self.sos)  # (n_sections, 2)
        self.zi: np.ndarray | None = None

    def reset(self) -> None:
        self.zi = None

    def process(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.n_channels:
            raise ValueError(f"expected (n, {self.n_channels}), got {x.shape}")
        if x.shape[0] == 0:
            return x.copy()
        if self.zi is None:
            # Steady-state initial conditions for the first sample (no start-up step).
            self.zi = self._zi_unit[:, :, None] * x[0][None, None, :]
        y, self.zi = sosfilt(self.sos, x, axis=0, zi=self.zi)
        return y


def causal_filter(x: np.ndarray, sos: np.ndarray) -> np.ndarray:
    """Offline equivalent of running StreamingFilter over the whole array."""
    f = StreamingFilter(sos, x.shape[1])
    return f.process(x)
