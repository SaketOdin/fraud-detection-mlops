"""Online feature store: per-entity state updated as transactions and labels stream in.

``get_features`` is called *before* ``ingest_transaction`` for the same transaction, so a request
at time ``t`` sees exactly the events strictly before ``t`` -- the offline rule.

The port (:class:`OnlineFeatureStore`) is what the scorer depends on. :class:`InMemoryOnlineStore`
is the only adapter shipped; a Redis adapter would keep the same per-entity state (sorted sets
of ``(ts, cents)`` per key, counters per merchant, a set of devices per card) behind this interface.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass
from datetime import datetime
from typing import Protocol

import pandas as pd

from fdm.data.generator import CATEGORY_NAMES
from fdm.features import definitions as fd


@dataclass(frozen=True)
class TxnEvent:
    """What the scorer knows about a transaction at authorisation time (no label)."""

    txn_id: str
    ts_us: int
    card_id: str
    device_id: str
    merchant_id: str
    merchant_category: str
    amount: float
    is_online: int
    lat: float
    lon: float

    @staticmethod
    def from_datetime(ts: datetime) -> int:
        return int(pd.Timestamp(ts).value // 1000)


class OnlineFeatureStore(Protocol):
    def get_features(self, txn: TxnEvent) -> dict[str, float]: ...

    def ingest_transaction(self, txn: TxnEvent) -> None: ...

    def ingest_label(self, merchant_id: str, label_ts_us: int) -> None: ...


class InMemoryOnlineStore:
    def __init__(self) -> None:
        self._windows: dict[tuple[str, str], deque[tuple[int, int]]] = defaultdict(deque)
        self._card_last: dict[str, tuple[int, float, float]] = {}
        self._card_devices: dict[str, dict[str, int]] = defaultdict(dict)  # card -> device -> first ts
        self._merchant_txns: dict[str, int] = defaultdict(int)
        self._merchant_labels: dict[str, int] = defaultdict(int)
        self.n_transactions = 0
        self.n_labels = 0

    # ------------------------------------------------------------------ reads
    def _velocity(self, entity: str, key: str, t: int, out: dict[str, float]) -> None:
        dq = self._windows.get((entity, key))
        cnt = dict.fromkeys(fd.WINDOWS, 0)
        cents = dict.fromkeys(fd.WINDOWS, 0)
        if dq:
            while dq and dq[0][0] < t - fd.MAX_WINDOW_US:
                dq.popleft()
            for ts, c in reversed(dq):
                age = t - ts
                for w, w_sec in fd.WINDOWS.items():
                    if age <= w_sec * fd.US_PER_SEC:
                        cnt[w] += 1
                        cents[w] += c
        for w in fd.WINDOWS:
            out[f"{entity}_cnt_{w}"] = float(cnt[w])
            out[f"{entity}_amt_{w}"] = cents[w] / 100.0

    def get_features(self, txn: TxnEvent) -> dict[str, float]:
        t = txn.ts_us
        f: dict[str, float] = {}
        f["amount"] = float(txn.amount)
        f["log_amount"] = math.log1p(txn.amount)
        f["is_online"] = float(txn.is_online)
        hour = fd.hour_of(t)
        f["hour"] = float(hour)
        f["is_night"] = float(hour < 6)
        for entity, key in (("card", txn.card_id), ("device", txn.device_id), ("merchant", txn.merchant_id)):
            self._velocity(entity, key, t, f)

        last = self._card_last.get(txn.card_id)
        if last is None:
            f["card_secs_since_last"] = fd.SECS_SINCE_CAP
            f["card_geo_km"] = 0.0
            f["card_geo_kmh"] = 0.0
        else:
            secs = min((t - last[0]) / fd.US_PER_SEC, fd.SECS_SINCE_CAP)
            km = fd.haversine_km(last[1], last[2], txn.lat, txn.lon)
            f["card_secs_since_last"] = secs
            f["card_geo_km"] = km
            f["card_geo_kmh"] = fd.geo_speed_kmh(km, secs)
        first = self._card_devices.get(txn.card_id, {}).get(txn.device_id)
        f["card_new_device"] = float(first is None)
        f["card_device_age_secs"] = 0.0 if first is None else min((t - first) / fd.US_PER_SEC, fd.SECS_SINCE_CAP)
        f["card_amt_ratio_7d"] = fd.amount_ratio(txn.amount, f["card_cnt_7d"], f["card_amt_7d"])

        n_past = float(self._merchant_txns.get(txn.merchant_id, 0))
        f["merchant_risk"] = fd.merchant_risk(float(self._merchant_labels.get(txn.merchant_id, 0)), n_past)
        for c in CATEGORY_NAMES:
            f[f"cat_{c}"] = float(txn.merchant_category == c)
        return f

    def vector(self, txn: TxnEvent, feature_names: list[str]) -> list[float]:
        f = self.get_features(txn)
        return [f[name] for name in feature_names]

    # ----------------------------------------------------------------- writes
    def ingest_transaction(self, txn: TxnEvent) -> None:
        cents = fd.to_cents(txn.amount)
        for entity, key in (("card", txn.card_id), ("device", txn.device_id), ("merchant", txn.merchant_id)):
            self._windows[(entity, key)].append((txn.ts_us, cents))
        self._card_last[txn.card_id] = (txn.ts_us, txn.lat, txn.lon)
        self._card_devices[txn.card_id].setdefault(txn.device_id, txn.ts_us)
        self._merchant_txns[txn.merchant_id] += 1
        self.n_transactions += 1

    def ingest_label(self, merchant_id: str, label_ts_us: int) -> None:
        self._merchant_labels[merchant_id] += 1
        self.n_labels += 1


def events_from_frame(txns: pd.DataFrame) -> list[TxnEvent]:
    ts = txns["ts"].to_numpy(dtype="datetime64[us]").astype("int64")
    return [
        TxnEvent(txn_id=str(r.txn_id), ts_us=int(t), card_id=str(r.card_id), device_id=str(r.device_id),
                 merchant_id=str(r.merchant_id), merchant_category=str(r.merchant_category), amount=float(r.amount),
                 is_online=int(r.is_online), lat=float(r.lat), lon=float(r.lon))
        for r, t in zip(txns.itertuples(index=False), ts, strict=True)
    ]


def replay(store: OnlineFeatureStore, txns: pd.DataFrame, label_events: pd.DataFrame | None = None,
           collect: bool = False) -> list[dict[str, float]]:
    """Stream transactions and label events through the store in time order.

    At equal timestamps a transaction is processed before a label (labels count only if strictly
    earlier, matching the offline ``label_ts < ts`` rule). Returns features per transaction if
    ``collect`` (used by the parity test and to warm a serving replica).
    """
    events = events_from_frame(txns.sort_values("ts", kind="stable"))
    labels: list[tuple[int, str]] = []
    if label_events is not None and len(label_events):
        lt = label_events["label_ts"].to_numpy(dtype="datetime64[us]").astype("int64")
        labels = sorted(zip((int(x) for x in lt), label_events["merchant_id"].astype(str), strict=True))
    out: list[dict[str, float]] = []
    j = 0
    for ev in events:
        while j < len(labels) and labels[j][0] < ev.ts_us:
            store.ingest_label(labels[j][1], labels[j][0])
            j += 1
        if collect:
            out.append(store.get_features(ev))
        store.ingest_transaction(ev)
    return out
