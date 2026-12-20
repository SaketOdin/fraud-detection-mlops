"""Population Stability Index with frozen reference bins.

Bins are fixed at training time from the reference window and stored in the model bundle, so
monitoring needs neither the training data nor a re-fit. Low-cardinality features (flags, hour,
category one-hots) get one bin per value; continuous ones get reference deciles.

Conventional reading: PSI < 0.1 stable, 0.1-0.2 moderate shift, > 0.2 major shift.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-4
PSI_MODERATE = 0.1
PSI_MAJOR = 0.2


@dataclass(frozen=True)
class BinProfile:
    edges: list[float]  # interior cut points; bin i = values in [edges[i-1], edges[i])
    expected: list[float]  # reference fraction per bin (len(edges) + 1)

    def fractions(self, x: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(np.asarray(self.edges), x, side="right")
        counts = np.bincount(idx, minlength=len(self.edges) + 1).astype(float)
        out: np.ndarray = counts / max(len(x), 1)
        return out

    def psi(self, x: np.ndarray) -> float:
        if len(x) == 0:
            return 0.0
        e = np.clip(np.asarray(self.expected), EPS, None)
        a = np.clip(self.fractions(x), EPS, None)
        return float(np.sum((a - e) * np.log(a / e)))


def build_bins(x: np.ndarray, n_bins: int = 10) -> BinProfile:
    x = np.asarray(x, dtype=float)
    uniq = np.unique(x)
    if len(uniq) <= n_bins:
        edges = ((uniq[1:] + uniq[:-1]) / 2).tolist()
    else:
        qs = np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1])
        edges = np.unique(qs).tolist()
    prof = BinProfile(edges=[float(v) for v in edges], expected=[])
    return BinProfile(edges=prof.edges, expected=prof.fractions(x).tolist())


@dataclass(frozen=True)
class ReferenceProfile:
    """Frozen snapshot of the reference window used for drift monitoring."""

    features: dict[str, BinProfile]
    score: BinProfile
    n: int
    start: str
    end: str
    score_mean: float
    fraud_rate: float
    extras: dict[str, float] = field(default_factory=dict)


def build_reference(X: np.ndarray, feature_names: list[str], scores: np.ndarray, y: np.ndarray,
                    start: str, end: str) -> ReferenceProfile:
    return ReferenceProfile(
        features={name: build_bins(X[:, i]) for i, name in enumerate(feature_names)},
        score=build_bins(scores),
        n=len(scores),
        start=start,
        end=end,
        score_mean=float(np.mean(scores)) if len(scores) else 0.0,
        fraud_rate=float(np.mean(y)) if len(y) else 0.0,
    )
