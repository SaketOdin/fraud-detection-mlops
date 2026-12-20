"""Training frames, label maturity and time-based splits.

Fraud labels arrive days after the transaction (chargebacks). Training on recent rows whose
labels have not arrived yet would teach the model that those frauds were legit, so a training
window only includes rows older than ``as_of - maturity_days`` and uses the labels *observed* at
``as_of``. Splits are by time, never random: train < valid < test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from fdm.data.generator import labels_as_of

US_PER_DAY = 86_400 * 1_000_000


@dataclass
class Frame:
    ids: np.ndarray
    ts: np.ndarray  # datetime64[us]
    X: np.ndarray
    y: np.ndarray
    amount: np.ndarray

    def __len__(self) -> int:
        return len(self.ids)

    def days(self) -> float:
        if len(self.ts) < 2:
            return 1.0
        span = (self.ts.max() - self.ts.min()).astype("timedelta64[us]").astype(np.int64) / US_PER_DAY
        return max(float(span), 1.0)

    def subset(self, mask: np.ndarray) -> Frame:
        return Frame(self.ids[mask], self.ts[mask], self.X[mask], self.y[mask], self.amount[mask])

    def start(self) -> str:
        return str(pd.Timestamp(self.ts.min())) if len(self) else ""

    def end(self) -> str:
        return str(pd.Timestamp(self.ts.max())) if len(self) else ""


def build_frame(features: pd.DataFrame, labels: pd.DataFrame, feature_names: list[str]) -> Frame:
    """Join features with observed labels (``txn_id, y``) and order by time."""
    df = features.merge(labels[["txn_id", "y"]], on="txn_id", how="inner").sort_values("ts", kind="stable")
    return Frame(
        ids=df["txn_id"].to_numpy(dtype=str),
        ts=df["ts"].to_numpy(dtype="datetime64[us]"),
        X=df[feature_names].to_numpy(dtype=float),
        y=df["y"].to_numpy(dtype=np.int8),
        amount=df["amount"].to_numpy(dtype=float),
    )


def mature_window(features: pd.DataFrame, txns: pd.DataFrame, feature_names: list[str],
                  start: pd.Timestamp | None, as_of: pd.Timestamp, maturity_days: int) -> Frame:
    """Rows in ``[start, as_of - maturity)`` with labels as known at ``as_of``."""
    cutoff = as_of - pd.Timedelta(days=maturity_days)
    mask = features["ts"] < cutoff
    if start is not None:
        mask &= features["ts"] >= start
    labels = pd.DataFrame({"txn_id": txns["txn_id"], "y": labels_as_of(txns, as_of)})
    return build_frame(features[mask], labels, feature_names)


def time_split(frame: Frame, fractions: tuple[float, float, float] = (0.7, 0.15, 0.15)) -> tuple[Frame, Frame, Frame]:
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions must sum to 1")
    t = frame.ts.astype(np.int64)
    lo, hi = t.min(), t.max()
    b1 = lo + (hi - lo) * fractions[0]
    b2 = lo + (hi - lo) * (fractions[0] + fractions[1])
    return frame.subset(t < b1), frame.subset((t >= b1) & (t < b2)), frame.subset(t >= b2)
