"""Offline (batch) point-in-time feature computation.

Vectorised over a whole transaction table. Every value for row ``i`` is computed from rows with
``ts < ts_i`` and label events with ``label_ts < ts_i`` only, so it is safe to train on and is
identical to what the online store produces at request time (see tests/test_feature_parity.py and
tests/test_no_leakage.py).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from fdm.data.generator import CATEGORY_NAMES
from fdm.features import definitions as fd


def _ts_us(s: pd.Series) -> np.ndarray:
    return np.asarray(s.to_numpy(dtype="datetime64[us]").astype(np.int64))


def _velocity(keys: pd.Series, ts: np.ndarray, cents: np.ndarray, prefix: str, out: dict[str, np.ndarray]) -> None:
    """Rolling count and spend over each window, closed on the left: [t - w, t)."""
    n = len(ts)
    codes = pd.factorize(keys)[0]
    order = np.lexsort((ts, codes))
    sc, st, sa = codes[order], ts[order], cents[order]
    csum = np.concatenate([[0], np.cumsum(sa)])  # exclusive prefix sums, int64 cents (exact)
    bounds = np.flatnonzero(np.diff(sc)) + 1
    starts = np.concatenate([[0], bounds])
    ends = np.concatenate([bounds, [n]])
    pos = np.arange(n)
    for w_name, w_sec in fd.WINDOWS.items():
        lo = np.empty(n, dtype=np.int64)
        w_us = w_sec * fd.US_PER_SEC
        for s, e in zip(starts, ends, strict=True):
            seg = st[s:e]
            lo[s:e] = np.searchsorted(seg, seg - w_us, side="left") + s
        cnt = pos - lo
        amt = (csum[pos] - csum[lo]) / 100.0
        cnt_out = np.empty(n)
        amt_out = np.empty(n)
        cnt_out[order] = cnt
        amt_out[order] = amt
        out[f"{prefix}_cnt_{w_name}"] = cnt_out
        out[f"{prefix}_amt_{w_name}"] = amt_out


def compute_features(txns: pd.DataFrame, label_events: pd.DataFrame | None = None) -> pd.DataFrame:
    """Return ``txn_id, ts`` + :data:`fd.FEATURE_NAMES` for every transaction, in time order.

    ``label_events`` holds ``merchant_id, label_ts`` of fraud chargebacks; only events strictly
    before each transaction contribute to ``merchant_risk``.
    """
    df = txns.sort_values("ts", kind="stable").reset_index(drop=True)
    n = len(df)
    ts = _ts_us(df["ts"])
    if n > 1 and not np.all(np.diff(ts) > 0):
        raise ValueError("transaction timestamps must be unique (strictly increasing once sorted)")
    amount = df["amount"].to_numpy(dtype=float)
    cents = np.round(amount * 100).astype(np.int64)
    out: dict[str, np.ndarray] = {}

    out["amount"] = amount
    out["log_amount"] = np.log1p(amount)
    out["is_online"] = df["is_online"].to_numpy(dtype=float)
    hour = ((ts // (3_600 * fd.US_PER_SEC)) % 24).astype(float)
    out["hour"] = hour
    out["is_night"] = (hour < 6).astype(float)

    for prefix, col in fd.ENTITIES.items():
        _velocity(df[col], ts, cents, prefix, out)

    # --- card sequence features (previous transaction of the same card)
    codes = pd.factorize(df["card_id"])[0]
    order = np.lexsort((ts, codes))
    sc = codes[order]
    has_prev = np.concatenate([[False], sc[1:] == sc[:-1]])
    prev = np.where(has_prev, np.concatenate([[0], order[:-1]]), -1)
    prev_of = np.full(n, -1)
    prev_of[order] = prev
    hp = prev_of >= 0
    secs = np.full(n, fd.SECS_SINCE_CAP)
    secs[hp] = np.minimum((ts[hp] - ts[prev_of[hp]]) / fd.US_PER_SEC, fd.SECS_SINCE_CAP)
    lat = df["lat"].to_numpy(dtype=float)
    lon = df["lon"].to_numpy(dtype=float)
    km = np.zeros(n)
    km[hp] = fd.haversine_km_vec(lat[prev_of[hp]], lon[prev_of[hp]], lat[hp], lon[hp])
    kmh = np.minimum(km / np.maximum(secs / 3600.0, 1.0 / 60.0), fd.GEO_SPEED_CAP_KMH)
    kmh[~hp] = 0.0
    out["card_secs_since_last"] = secs
    out["card_geo_km"] = km
    out["card_geo_kmh"] = kmh
    pair = df.groupby(["card_id", "device_id"], sort=False)
    out["card_new_device"] = (pair.cumcount() == 0).to_numpy(float)
    first_seen = pair["ts"].transform("min").to_numpy(dtype="datetime64[us]").astype(np.int64)
    out["card_device_age_secs"] = np.minimum((ts - first_seen) / fd.US_PER_SEC, fd.SECS_SINCE_CAP)
    c7, a7 = out["card_cnt_7d"], out["card_amt_7d"]
    safe = (c7 > 0) & (a7 > 0)
    ratio = np.ones(n)
    ratio[safe] = amount[safe] / (a7[safe] / c7[safe])
    out["card_amt_ratio_7d"] = ratio

    # --- merchant risk from *past* labels only (label delay respected via label_ts < ts)
    m_past = df.groupby("merchant_id", sort=False).cumcount().to_numpy(dtype=float)
    known = np.zeros(n)
    if label_events is not None and len(label_events):
        lab = label_events[["merchant_id", "label_ts"]].copy()
        lab["label_us"] = _ts_us(lab["label_ts"])
        by_m = {m: np.sort(g["label_us"].to_numpy()) for m, g in lab.groupby("merchant_id")}
        for m, idx in df.groupby("merchant_id", sort=False).indices.items():
            arr = by_m.get(m)
            if arr is not None:
                known[idx] = np.searchsorted(arr, ts[idx], side="left")
    out["merchant_risk"] = (known + fd.MERCHANT_RISK_PRIOR * fd.MERCHANT_RISK_STRENGTH) / (
        m_past + fd.MERCHANT_RISK_STRENGTH
    )

    cats = df["merchant_category"].to_numpy()
    for c in CATEGORY_NAMES:
        out[f"cat_{c}"] = (cats == c).astype(float)

    feats = pd.DataFrame({k: out[k] for k in fd.FEATURE_NAMES})
    feats.insert(0, "ts", df["ts"].to_numpy())
    feats.insert(0, "txn_id", df["txn_id"].to_numpy())
    return feats
