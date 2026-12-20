from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fdm.config import Settings
from fdm.data.public_adapter import PUBLIC_FEATURES, load_creditcard_csv, train_public


def _fake_creditcard_csv(path, n=6000, seed=0):
    """A file in the public dataset's *layout* (random numbers, not the real data)."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.03).astype(int)
    df = pd.DataFrame({"Time": np.sort(rng.integers(0, 172_800, n))})
    for i in range(1, 29):
        df[f"V{i}"] = rng.normal(0, 1, n) + (y * (2.0 if i in (3, 10, 14) else 0.0))
    df["Amount"] = np.round(rng.lognormal(3, 1, n), 2)
    df["Class"] = y
    df.to_csv(path, index=False)


def test_loader_maps_schema(tmp_path):
    p = tmp_path / "creditcard.csv"
    _fake_creditcard_csv(p, n=500)
    df = load_creditcard_csv(p)
    assert list(df.columns[2:2 + 28]) == [f"V{i}" for i in range(1, 29)]
    assert df["ts"].is_monotonic_increasing and df["ts"].is_unique
    assert set(PUBLIC_FEATURES) <= set(df.columns)


def test_schema_mismatch_is_rejected(tmp_path):
    p = tmp_path / "other.csv"
    pd.DataFrame({"a": [1], "b": [2]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="schema"):
        load_creditcard_csv(p)


@pytest.mark.slow
def test_train_public_runs_the_same_training_core(tmp_path):
    p = tmp_path / "creditcard.csv"
    _fake_creditcard_csv(p)
    out = train_public(Settings(work_dir=tmp_path / "ws", registry_backend="local"), p, n_trials=1)
    assert out["models"]["lgbm"]["test"]["pr_auc"] > 0.3
