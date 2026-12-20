"""Training/serving skew: the online store must reproduce the offline table exactly."""

from __future__ import annotations

import numpy as np
import pandas as pd

from fdm.features.definitions import FEATURE_NAMES
from fdm.features.offline import compute_features
from fdm.features.online import InMemoryOnlineStore, replay


def test_online_replay_matches_offline_for_every_feature(small_data):
    txns = small_data.transactions.iloc[:6000]
    labels = small_data.labels[small_data.labels["label_ts"] < txns["ts"].max()]
    offline = compute_features(txns, labels)
    online = pd.DataFrame(replay(InMemoryOnlineStore(), txns, labels, collect=True))
    assert list(online.columns) == FEATURE_NAMES
    for col in FEATURE_NAMES:
        np.testing.assert_allclose(online[col].to_numpy(), offline[col].to_numpy(), rtol=1e-9, atol=1e-9,
                                   err_msg=f"skew in {col}")
    assert offline["merchant_risk"].nunique() > 1  # labels actually flowed in


def test_scoring_does_not_mutate_until_ingested(small_data):
    store = InMemoryOnlineStore()
    txns = small_data.transactions.iloc[:500]
    replay(store, txns)
    from fdm.features.online import events_from_frame

    nxt = events_from_frame(small_data.transactions.iloc[500:501])[0]
    first = store.get_features(nxt)
    assert store.get_features(nxt) == first
    store.ingest_transaction(nxt)
    assert store.n_transactions == 501
