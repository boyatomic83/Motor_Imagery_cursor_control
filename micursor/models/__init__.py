"""Decoder pipelines. Every decoder consumes band-passed windows (n, 22, 500) at 250 Hz."""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from pyriemann.classification import MDM
from pyriemann.estimation import Covariances
from pyriemann.spatialfilters import CSP
from pyriemann.tangentspace import TangentSpace
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from .. import config as C

# Pass-band used by each pipeline. Covariance methods work best on the mu+beta band
# where event-related desynchronisation lives; EEGNet learns its own spectral filters
# so it gets a wider band.
PIPELINES = {
    "csp_lda": dict(band=(8.0, 30.0), label="CSP + LDA"),
    "mdm": dict(band=(8.0, 30.0), label="Riemannian MDM"),
    "ts_lr": dict(band=(8.0, 30.0), label="Riemannian Tangent Space + LR"),
    "eegnet": dict(band=(4.0, 40.0), label="EEGNet-8,2"),
}


def build_estimator(name: str, **kw):
    if name == "csp_lda":
        return make_pipeline(
            Covariances("oas"), CSP(nfilter=8, log=True),
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        )
    if name == "mdm":
        return make_pipeline(Covariances("oas"), MDM(metric="riemann"))
    if name == "ts_lr":
        return make_pipeline(
            Covariances("oas"), TangentSpace(metric="riemann"),
            LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced"),
        )
    if name == "eegnet":
        from .eegnet import EEGNetClassifier
        return EEGNetClassifier(**kw)
    raise ValueError(f"unknown pipeline {name!r}; choose from {list(PIPELINES)}")


@dataclass
class MIDecoder:
    """A trained decoder plus everything the online system needs to reproduce its input."""

    pipeline: str
    subject: int
    classes: list[str]                 # names, order matches predict_proba columns
    band: tuple[float, float]
    window: int = C.WINDOW
    fs: int = C.FS
    estimator: object = None
    meta: dict = field(default_factory=dict)

    def fit(self, X: np.ndarray, y: np.ndarray, groups: np.ndarray | None = None) -> "MIDecoder":
        if self.pipeline == "eegnet":
            self.estimator.fit(X, y, groups=groups)
        else:
            self.estimator.fit(X, y)
        fitted = np.asarray(self._final().classes_)
        assert [C.CLASSES[i] for i in fitted] == self.classes, (fitted, self.classes)
        return self

    def _final(self):
        est = self.estimator
        return est[-1] if hasattr(est, "steps") else est

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.estimator.predict_proba(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Returns class indices into config.CLASSES."""
        idx = np.array([C.CLASSES.index(c) for c in self.classes])
        return idx[self.predict_proba(X).argmax(1)]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)

    @staticmethod
    def load(path: Path) -> "MIDecoder":
        # Only load model files you produced yourself: pickle can execute code.
        with open(path, "rb") as f:
            return pickle.load(f)


def new_decoder(pipeline: str, subject: int, include_rest: bool, **kw) -> MIDecoder:
    classes = C.CLASSES if include_rest else C.MI_CLASSES
    return MIDecoder(
        pipeline=pipeline, subject=subject, classes=list(classes),
        band=PIPELINES[pipeline]["band"], estimator=build_estimator(pipeline, **kw),
    )
