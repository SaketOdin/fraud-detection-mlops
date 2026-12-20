"""Adapter for the public "credit card fraud" CSV layout (``Time, V1..V28, Amount, Class``).

Bring your own file: nothing is downloaded here (the common copy needs an account to fetch).
That dataset is two days of anonymised, PCA-transformed transactions with no customer, merchant
or device identifiers, so the entity/velocity/geo features of this project cannot be computed on
it. The adapter maps it onto the *same* training core instead: time-based split, logistic
regression + LightGBM, calibration, cost-based thresholds and the same metrics. Labels are taken
as immediately known (the file has no label timestamps).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fdm.config import Settings
from fdm.training.split import Frame
from fdm.training.train import TrainConfig, train_on_frame

PUBLIC_FEATURE_VERSION = "public-creditcard-v1"
V_COLS = [f"V{i}" for i in range(1, 29)]
REQUIRED = ["Time", *V_COLS, "Amount", "Class"]
PUBLIC_FEATURES = [*V_COLS, "amount", "log_amount", "hour"]


def load_creditcard_csv(path: Path, start: str = "2013-09-01") -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"{path} does not follow the creditcard.csv schema; missing {missing[:5]}")
    df = df.sort_values("Time", kind="stable").reset_index(drop=True)
    secs = df["Time"].to_numpy(dtype=float)
    us = (secs * 1_000_000).astype(np.int64)
    idx = np.arange(len(us), dtype=np.int64)
    us = np.maximum.accumulate(us - idx) + idx  # unique, increasing timestamps
    out = pd.DataFrame({
        "txn_id": [f"p{i:07d}" for i in range(len(df))],
        "ts": pd.Timestamp(start) + pd.to_timedelta(us, unit="us"),
        **{c: df[c].astype(float).to_numpy() for c in V_COLS},
        "amount": df["Amount"].astype(float).to_numpy(),
        "log_amount": np.log1p(df["Amount"].astype(float).to_numpy()),
        "hour": ((secs // 3600) % 24).astype(float),
        "y": df["Class"].astype(np.int8).to_numpy(),
    })
    return out


def to_frame(df: pd.DataFrame) -> Frame:
    return Frame(ids=df["txn_id"].to_numpy(dtype=str), ts=df["ts"].to_numpy(dtype="datetime64[us]"),
                 X=df[PUBLIC_FEATURES].to_numpy(dtype=float), y=df["y"].to_numpy(dtype=np.int8),
                 amount=df["amount"].to_numpy(dtype=float))


def train_public(s: Settings, csv_path: Path, n_trials: int = 10) -> dict[str, Any]:
    from fdm.pipeline.steps import Workspace, cost_config

    df = load_creditcard_csv(csv_path)
    frame = to_frame(df)
    cfg = TrainConfig(n_trials=n_trials, seed=s.seed, cost=cost_config(s))
    result = train_on_frame(frame, PUBLIC_FEATURES, PUBLIC_FEATURE_VERSION, cfg, name_prefix="public",
                            data_meta={"source": str(csv_path), "synthetic": False},
                            window={"as_of": str(df["ts"].max()), "window_start": str(df["ts"].min())})
    ws = Workspace(s.work_dir)
    out: dict[str, Any] = {"selected": result.best.model_id, "rows": len(df), "fraud": int(df["y"].sum()),
                           "split": result.split, "models": {}}
    for kind, b in result.bundles.items():
        path = b.save(ws.models / b.model_id / "bundle.joblib")
        (ws.models / b.model_id / "metrics.json").write_text(json.dumps(b.summary(), indent=2, default=str))
        out["models"][kind] = {"model_id": b.model_id, "path": str(path),
                               "test": {k: round(v, 5) for k, v in b.metrics["test"].items()}}
    return out
