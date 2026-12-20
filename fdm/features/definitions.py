"""Single source of truth for feature definitions.

Both the offline (batch, vectorised) and the online (per-request, incremental) implementations
import the windows, constants and *formulas* from here; only state management differs. The parity
test (tests/test_feature_parity.py) replays a stream through the online store and checks every
value against the offline table.

Point-in-time rule: a feature for a transaction at time ``t`` may only use transactions with
``ts < t`` (strictly before; timestamps are unique) and label events with ``label_ts < t``.
The transaction's own label is never visible.
"""

from __future__ import annotations

import math

import numpy as np

from fdm.data.generator import CATEGORY_NAMES

FEATURE_VERSION = "v1"

US_PER_SEC = 1_000_000
WINDOWS: dict[str, int] = {"1h": 3_600, "24h": 86_400, "7d": 604_800}  # seconds
MAX_WINDOW_US = max(WINDOWS.values()) * US_PER_SEC
ENTITIES: dict[str, str] = {"card": "card_id", "device": "device_id", "merchant": "merchant_id"}

SECS_SINCE_CAP = 30 * 86_400.0  # "no previous transaction" is encoded as the cap
GEO_SPEED_CAP_KMH = 5_000.0
MERCHANT_RISK_PRIOR = 0.01  # smoothed toward this rate
MERCHANT_RISK_STRENGTH = 50.0  # pseudo-transactions behind the prior

BASE_FEATURES = ["amount", "log_amount", "is_online", "hour", "is_night"]
VELOCITY_FEATURES = [f"{e}_{stat}_{w}" for e in ENTITIES for w in WINDOWS for stat in ("cnt", "amt")]
CARD_FEATURES = [
    "card_secs_since_last", "card_geo_km", "card_geo_kmh", "card_new_device", "card_device_age_secs",
    "card_amt_ratio_7d",
]
# A cumulative "merchant transaction count" is deliberately *not* a feature: it grows with time, so
# it drifts by construction and lets a model key on calendar time. It only feeds merchant_risk.
MERCHANT_FEATURES = ["merchant_risk"]
CATEGORY_FEATURES = [f"cat_{c}" for c in CATEGORY_NAMES]

FEATURE_NAMES: list[str] = (
    BASE_FEATURES + VELOCITY_FEATURES + CARD_FEATURES + MERCHANT_FEATURES + CATEGORY_FEATURES
)

# Human-readable phrases for explanations / case notes.
DESCRIPTIONS: dict[str, str] = {
    "amount": "transaction amount",
    "log_amount": "transaction amount (log)",
    "is_online": "card-not-present (online) channel",
    "hour": "hour of day",
    "is_night": "night-time transaction (00:00-05:59)",
    "card_secs_since_last": "time since the card's previous transaction",
    "card_geo_km": "distance from the card's previous transaction",
    "card_geo_kmh": "implied travel speed since the previous transaction",
    "card_new_device": "first time this device is seen on this card",
    "card_device_age_secs": "time since this device was first used with this card",
    "card_amt_ratio_7d": "amount relative to the card's 7-day average",
    "merchant_risk": "merchant's historical fraud rate (labels known so far)",
}
for _e in ENTITIES:
    for _w in WINDOWS:
        DESCRIPTIONS[f"{_e}_cnt_{_w}"] = f"number of {_e} transactions in the previous {_w}"
        DESCRIPTIONS[f"{_e}_amt_{_w}"] = f"{_e} spend in the previous {_w}"
for _c in CATEGORY_NAMES:
    DESCRIPTIONS[f"cat_{_c}"] = f"merchant category is {_c.replace('_', ' ')}"


def to_cents(amount: float) -> int:
    """Velocity sums are accumulated in integer cents so offline and online sums match exactly."""
    return int(round(amount * 100))


def hour_of(ts_us: int) -> int:
    return int((ts_us // (3_600 * US_PER_SEC)) % 24)


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dphi = p2 - p1
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlmb / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def haversine_km_vec(lat1: np.ndarray, lon1: np.ndarray, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    out: np.ndarray = 2 * 6371.0 * np.arcsin(np.minimum(1.0, np.sqrt(a)))
    return out


def geo_speed_kmh(km: float, secs: float) -> float:
    return min(km / max(secs / 3600.0, 1.0 / 60.0), GEO_SPEED_CAP_KMH)


def merchant_risk(known_fraud_labels: float, past_txns: float) -> float:
    return (known_fraud_labels + MERCHANT_RISK_PRIOR * MERCHANT_RISK_STRENGTH) / (past_txns + MERCHANT_RISK_STRENGTH)


def amount_ratio(amount: float, cnt_7d: float, amt_7d: float) -> float:
    return amount / (amt_7d / cnt_7d) if cnt_7d > 0 and amt_7d > 0 else 1.0
