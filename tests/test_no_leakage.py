"""Point-in-time correctness: features at time t never depend on anything at or after t."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from fdm.features.definitions import FEATURE_NAMES
from fdm.features.offline import compute_features


@pytest.mark.parametrize("frac", [0.3, 0.6, 0.9])
def test_features_unchanged_when_future_rows_removed(small_data, small_features, frac):
    t, labels = small_data.transactions, small_data.labels
    cut = t["ts"].quantile(frac)
    past = t[t["ts"] < cut]
    past_labels = labels[labels["label_ts"] < cut]  # the future includes labels not yet arrived
    truncated = compute_features(past, past_labels)
    full = small_features[small_features["ts"] < cut].reset_index(drop=True)
    assert len(truncated) == len(full)
    for col in FEATURE_NAMES:
        np.testing.assert_allclose(truncated[col].to_numpy(), full[col].to_numpy(), rtol=1e-12, atol=1e-12, err_msg=col)


def test_own_and_future_labels_are_invisible(small_data, small_features):
    t, labels = small_data.transactions, small_data.labels
    flipped = t.copy()
    flipped["is_fraud"] = 1 - flipped["is_fraud"]  # labels are not an input at all
    again = compute_features(flipped, labels)
    pd.testing.assert_frame_equal(again, small_features)


def _txn(i: int, ts: str, card: str = "c1", device: str = "d1", merchant: str = "m1", amount: float = 10.0,
         lat: float = 40.0, lon: float = -74.0) -> dict:
    return {"txn_id": f"t{i}", "ts": pd.Timestamp(ts), "customer_id": card, "card_id": card, "merchant_id": merchant,
            "merchant_category": "grocery", "device_id": device, "amount": amount, "is_online": 1, "lat": lat,
            "lon": lon, "is_fraud": 0, "fraud_type": "none", "label_ts": pd.NaT}


def test_hand_computed_windows_and_label_delay():
    rows = [
        _txn(0, "2026-01-01 10:00:00", amount=5.0),
        _txn(1, "2026-01-01 10:30:00", amount=7.5),
        _txn(2, "2026-01-01 11:00:00", amount=1.0),  # exactly 1h after t0: [t-1h, t) includes t0
        _txn(3, "2026-01-01 11:00:01", amount=2.0, device="d2", lat=51.5, lon=-0.1),
        _txn(4, "2026-01-02 12:00:00", amount=100.0),
    ]
    txns = pd.DataFrame(rows)
    # fraud label on t1 arrives at 2026-01-01 23:00 -> visible to t4 only
    labels = pd.DataFrame({"txn_id": ["t1"], "card_id": ["c1"], "merchant_id": ["m1"],
                           "label_ts": [pd.Timestamp("2026-01-01 23:00:00")]})
    f = compute_features(txns, labels).set_index("txn_id")
    assert f.loc["t0", "card_cnt_1h"] == 0 and f.loc["t0", "card_secs_since_last"] == 30 * 86400
    assert f.loc["t2", "card_cnt_1h"] == 2 and f.loc["t2", "card_amt_1h"] == 12.5
    assert f.loc["t3", "card_cnt_1h"] == 2  # t0 is now 1h01s old
    assert f.loc["t3", "card_amt_24h"] == 13.5
    assert f.loc["t3", "card_new_device"] == 1 and f.loc["t2", "card_new_device"] == 0
    assert f.loc["t3", "card_geo_km"] > 5000 and f.loc["t3", "card_geo_kmh"] == 5000.0
    assert f.loc["t4", "card_cnt_24h"] == 0 and f.loc["t4", "card_cnt_7d"] == 4
    # merchant risk: prior 0.01 * 50 pseudo-txns; t3 sees 3 past txns and 0 labels, t4 sees 4 txns and 1 label
    assert f.loc["t3", "merchant_risk"] == pytest.approx(0.5 / 53)
    assert f.loc["t4", "merchant_risk"] == pytest.approx(1.5 / 54)
    assert f.loc["t4", "card_amt_ratio_7d"] == pytest.approx(100 / (15.5 / 4))


def test_duplicate_timestamps_rejected():
    txns = pd.DataFrame([_txn(0, "2026-01-01 10:00:00"), _txn(1, "2026-01-01 10:00:00")])
    with pytest.raises(ValueError, match="unique"):
        compute_features(txns)
