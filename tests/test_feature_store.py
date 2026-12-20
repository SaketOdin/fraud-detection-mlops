from __future__ import annotations

import pandas as pd
import pytest

from fdm.features.definitions import FEATURE_NAMES, FEATURE_VERSION
from fdm.features.store import OfflineFeatureStore


def test_write_and_point_in_time_range_read(tmp_path, small_features):
    store = OfflineFeatureStore(tmp_path / "fs")
    store.write(small_features)
    assert store.version() == FEATURE_VERSION
    lo, hi = small_features["ts"].quantile(0.25), small_features["ts"].quantile(0.5)
    part = store.read(lo, hi)
    expected = small_features[(small_features["ts"] >= lo) & (small_features["ts"] < hi)]
    assert len(part) == len(expected)
    assert part["ts"].is_monotonic_increasing
    assert list(part.columns) == ["txn_id", "ts", *FEATURE_NAMES]
    pd.testing.assert_series_equal(part["card_cnt_24h"].reset_index(drop=True),
                                   expected["card_cnt_24h"].reset_index(drop=True))
    only = store.read(columns=["txn_id", "amount"])
    assert list(only.columns) == ["txn_id", "amount"] and len(only) == len(small_features)


def test_rejects_incomplete_frames_and_empty_store(tmp_path, small_features):
    store = OfflineFeatureStore(tmp_path / "fs")
    with pytest.raises(FileNotFoundError):
        store.read()
    with pytest.raises(ValueError, match="missing"):
        store.write(small_features.drop(columns=["merchant_risk"]))
