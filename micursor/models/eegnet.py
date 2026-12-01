"""EEGNet-8,2 (Lawhern et al., 2018, J. Neural Eng.) in PyTorch with a sklearn-style wrapper."""
from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.base import BaseEstimator, ClassifierMixin
from torch import nn


class _MaxNorm(nn.Module):
    """Wraps a layer and renormalises its weight to a max L2 norm after each step."""

    def __init__(self, layer: nn.Module, max_norm: float):
        super().__init__()
        self.layer, self.max_norm = layer, max_norm

    def renorm(self) -> None:
        with torch.no_grad():
            w = self.layer.weight
            w.copy_(torch.renorm(w, p=2, dim=0, maxnorm=self.max_norm))

    def forward(self, x):
        return self.layer(x)


class EEGNet(nn.Module):
    def __init__(self, n_channels: int, n_classes: int, n_samples: int,
                 F1: int = 8, D: int = 2, F2: int = 16, kern_len: int = 64,
                 sep_len: int = 16, dropout: float = 0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, kern_len), padding=(0, kern_len // 2), bias=False),
            nn.BatchNorm2d(F1),
        )
        self.depthwise = _MaxNorm(nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False), 1.0)
        self.block2 = nn.Sequential(
            nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(dropout),
            nn.Conv2d(F1 * D, F1 * D, (1, sep_len), padding=(0, sep_len // 2), groups=F1 * D, bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(dropout),
            nn.Flatten(),
        )
        with torch.no_grad():
            n_feat = self._features(torch.zeros(1, 1, n_channels, n_samples)).shape[1]
        self.classifier = _MaxNorm(nn.Linear(n_feat, n_classes), 0.25)

    def _features(self, x):
        return self.block2(self.depthwise(self.block1(x)))

    def forward(self, x):  # x: (batch, 1, channels, samples)
        return self.classifier(self._features(x))

    def apply_constraints(self) -> None:
        self.depthwise.renorm()
        self.classifier.renorm()


class EEGNetClassifier(BaseEstimator, ClassifierMixin):
    """sklearn-compatible EEGNet. Input X: (n, channels, samples) band-passed EEG in uV.

    `decimate` keeps every k-th sample (inputs are already low-passed well below the new
    Nyquist by the band-pass filter), so 2 s @ 250 Hz -> 250 samples @ 125 Hz, close to
    the 128 Hz configuration of the original paper.
    """

    def __init__(self, decimate: int = 2, max_epochs: int = 300, patience: int = 60,
                 batch_size: int = 64, lr: float = 1e-3, val_fraction: float = 0.2,
                 n_threads: int = 1, seed: int = 0, verbose: bool = False):
        self.decimate = decimate
        self.max_epochs = max_epochs
        self.patience = patience
        self.batch_size = batch_size
        self.lr = lr
        self.val_fraction = val_fraction
        self.n_threads = n_threads
        self.seed = seed
        self.verbose = verbose

    # -- helpers -------------------------------------------------------------------
    def _prep(self, X: np.ndarray) -> torch.Tensor:
        X = X[:, :, :: self.decimate] / self.scale_
        return torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))[:, None]

    def fit(self, X, y, groups=None):
        torch.set_num_threads(self.n_threads)
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        self.classes_ = np.unique(y)
        y_idx = np.searchsorted(self.classes_, y)
        self.scale_ = float(np.std(X))

        # Validation split by trial (crops of one trial never straddle train/val).
        g = groups if groups is not None else np.arange(len(y))
        ug = rng.permutation(np.unique(g))
        val_g = set(ug[: max(1, int(len(ug) * self.val_fraction))])
        is_val = np.array([gi in val_g for gi in g])

        Xt = self._prep(X)
        yt = torch.from_numpy(y_idx).long()
        tr_idx, va_idx = np.where(~is_val)[0], np.where(is_val)[0]

        n_ch, n_s = Xt.shape[2], Xt.shape[3]
        self.model_ = EEGNet(n_ch, len(self.classes_), n_s)
        opt = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        counts = np.bincount(y_idx[tr_idx], minlength=len(self.classes_))
        weight = torch.tensor(len(tr_idx) / (len(counts) * np.maximum(counts, 1)), dtype=torch.float32)
        loss_fn = nn.CrossEntropyLoss(weight=weight)

        best_loss, best_state, best_epoch = np.inf, None, 0
        self.history_ = []
        for epoch in range(self.max_epochs):
            self.model_.train()
            perm = rng.permutation(tr_idx)
            for i in range(0, len(perm), self.batch_size):
                b = perm[i: i + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.model_(Xt[b]), yt[b])
                loss.backward()
                opt.step()
                self.model_.apply_constraints()
            self.model_.eval()
            with torch.no_grad():
                logits = self.model_(Xt[va_idx])
                vl = float(loss_fn(logits, yt[va_idx]))
                va = float((logits.argmax(1) == yt[va_idx]).float().mean())
            self.history_.append((epoch, vl, va))
            if vl < best_loss:
                best_loss, best_epoch = vl, epoch
                best_state = copy.deepcopy(self.model_.state_dict())
            if self.verbose and epoch % 10 == 0:
                print(f"  epoch {epoch:3d} val_loss {vl:.3f} val_acc {va:.3f}")
            if epoch - best_epoch > self.patience:
                break
        self.model_.load_state_dict(best_state)
        self.model_.eval()
        self.best_epoch_ = best_epoch
        return self

    def predict_proba(self, X):
        with torch.inference_mode():
            return torch.softmax(self.model_(self._prep(X)), dim=1).numpy().astype(np.float64)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(1)]
