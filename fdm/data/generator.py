"""Seeded synthetic card-transaction generator with planted fraud patterns and switchable drift.

**All data produced here is synthetic.** It is shaped to exercise a real fraud pipeline
(entities, velocity, geo, delayed labels, drift) but it is not drawn from any real
distribution, and model results on it do not transfer to real fraud data.

What is planted:

* legit behaviour: customers with home cities, 1-2 personal devices, favourite merchants,
  card-present vs online mix, lognormal amounts per category, occasional legit travel
  (genuine geo jumps) and phone upgrades (genuine new devices) so the easy signals are noisy;
* ``card_testing``: a burst of tiny online charges from a fresh device, then a cash-out;
* ``account_takeover``: a new device plus a geo jump, several high-value online purchases;
* ``collusion``: a ring of merchants processing cloned cards at night for round amounts;
* ``amount_anomaly``: a stolen physical card used locally for many times the usual spend.

Drift (``drift_start_day``): from that day legit spend inflates (+50%) and moves online, card testing
uses mid-sized amounts spread over hours, most account takeovers hijack the victim's own device
and home connection and shop at the victim's usual online merchants for modest amounts (only the
burst gives them away), and a second collusion ring with non-round daytime
amounts appears. A model trained before the drift loses much of its signal.

Labels arrive late: each fraud gets a ``label_ts`` (chargeback time) 1 day + Exp(6 days) after
the transaction. Legit rows never get a label event.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

US_PER_SEC = 1_000_000
US_PER_DAY = 86_400 * US_PER_SEC

CITIES: list[tuple[str, float, float]] = [
    ("new_york", 40.71, -74.01), ("los_angeles", 34.05, -118.24), ("chicago", 41.88, -87.63),
    ("houston", 29.76, -95.37), ("phoenix", 33.45, -112.07), ("philadelphia", 39.95, -75.17),
    ("san_antonio", 29.42, -98.49), ("san_diego", 32.72, -117.16), ("dallas", 32.78, -96.80),
    ("seattle", 47.61, -122.33), ("denver", 39.74, -104.99), ("boston", 42.36, -71.06),
    ("miami", 25.76, -80.19), ("atlanta", 33.75, -84.39), ("minneapolis", 44.98, -93.27),
    ("portland", 45.52, -122.68),
]
FOREIGN: list[tuple[str, float, float]] = [
    ("london", 51.51, -0.13), ("lagos", 6.52, 3.38), ("moscow", 55.76, 37.62),
    ("sao_paulo", -23.55, -46.63), ("manila", 14.60, 120.98), ("bucharest", 44.43, 26.10),
]

# category -> (log-mean amount, probability a merchant of this category is online-only, merchant weight)
CATEGORIES: dict[str, tuple[float, float, float]] = {
    "grocery": (3.6, 0.05, 0.20),
    "restaurant": (3.3, 0.0, 0.18),
    "fuel": (3.7, 0.0, 0.10),
    "pharmacy": (3.2, 0.05, 0.07),
    "fashion": (4.2, 0.35, 0.12),
    "electronics": (5.0, 0.45, 0.08),
    "travel": (5.6, 0.70, 0.05),
    "digital_goods": (2.7, 1.0, 0.08),
    "jewelry": (5.4, 0.20, 0.03),
    "entertainment": (3.3, 0.30, 0.09),
}
CATEGORY_NAMES: list[str] = list(CATEGORIES)

# Share of legit transactions by hour of day (UTC is treated as local time for simplicity).
_HOUR_WEIGHTS = np.array(
    [0.5, 0.3, 0.2, 0.2, 0.2, 0.4, 1.0, 2.0, 3.0, 4.0, 4.5, 5.0,
     5.5, 5.0, 4.5, 4.5, 5.0, 5.5, 6.0, 5.5, 4.5, 3.5, 2.0, 1.0]
)
HOUR_PROBS = _HOUR_WEIGHTS / _HOUR_WEIGHTS.sum()

TXN_COLUMNS = [
    "txn_id", "ts", "customer_id", "card_id", "merchant_id", "merchant_category",
    "device_id", "amount", "is_online", "lat", "lon",
]
LABEL_COLUMNS = ["is_fraud", "fraud_type", "label_ts"]


@dataclass(frozen=True)
class FraudRates:
    """Fraud episodes per day per 1,000 customers."""

    card_testing: float = 0.25
    account_takeover: float = 0.35
    collusion: float = 0.06
    amount_anomaly: float = 0.50


@dataclass(frozen=True)
class GeneratorConfig:
    seed: int = 42
    n_customers: int = 2000
    n_merchants: int = 400
    start: str = "2026-01-01"
    n_days: int = 182
    txn_rate_per_day: float = 0.6
    drift_start_day: int | None = None
    rates: FraudRates = field(default_factory=FraudRates)
    drift_rates: FraudRates = field(
        default_factory=lambda: FraudRates(card_testing=0.30, account_takeover=0.80, collusion=0.08,
                                           amount_anomaly=0.50)
    )
    label_delay_mean_days: float = 6.0
    ring_size: int = 6

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass
class GeneratedData:
    transactions: pd.DataFrame  # TXN_COLUMNS + LABEL_COLUMNS (labels are ground truth; see labels_as_of)
    labels: pd.DataFrame  # label *events*: txn_id, card_id, merchant_id, label_ts (frauds only)
    config: GeneratorConfig

    def save(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        self.transactions.to_parquet(out_dir / "transactions.parquet", index=False)
        self.labels.to_parquet(out_dir / "labels.parquet", index=False)
        meta = {"generator": self.config.to_dict(), "synthetic": True, **summarize(self.transactions)}
        (out_dir / "generator.json").write_text(json.dumps(meta, indent=2, default=str))


def summarize(txns: pd.DataFrame) -> dict[str, object]:
    return {
        "n_transactions": int(len(txns)),
        "n_fraud": int(txns["is_fraud"].sum()),
        "fraud_rate": round(float(txns["is_fraud"].mean()), 5),
        "fraud_by_type": {str(k): int(v) for k, v in txns.loc[txns["is_fraud"] == 1, "fraud_type"]
                          .value_counts().sort_index().items()},
        "start": str(txns["ts"].min()),
        "end": str(txns["ts"].max()),
    }


class _Rows:
    """Column-wise accumulator for fraud rows."""

    def __init__(self) -> None:
        self.cols: dict[str, list[object]] = {
            k: [] for k in ("cust", "merchant", "device", "ts_us", "amount", "is_online", "lat", "lon",
                            "fraud_type")
        }

    def add(self, *, cust: int, merchant: int, device: str, ts_us: int, amount: float, is_online: int,
            lat: float, lon: float, fraud_type: str) -> None:
        for k, v in (("cust", cust), ("merchant", merchant), ("device", device), ("ts_us", ts_us),
                     ("amount", amount), ("is_online", is_online), ("lat", lat), ("lon", lon),
                     ("fraud_type", fraud_type)):
            self.cols[k].append(v)

    def __len__(self) -> int:
        return len(self.cols["cust"])


def generate(cfg: GeneratorConfig) -> GeneratedData:
    rng = np.random.default_rng(cfg.seed)
    start_us = int(pd.Timestamp(cfg.start).value // 1000)
    n_c, n_m = cfg.n_customers, cfg.n_merchants
    city_lat = np.array([c[1] for c in CITIES])
    city_lon = np.array([c[2] for c in CITIES])
    n_cities = len(CITIES)

    # ---------------- customers ----------------
    home = rng.integers(0, n_cities, n_c)
    home_lat = city_lat[home] + rng.normal(0, 0.08, n_c)
    home_lon = city_lon[home] + rng.normal(0, 0.08, n_c)
    spend_scale = rng.normal(0, 0.35, n_c)
    rate = rng.gamma(2.0, cfg.txn_rate_per_day / 2.0, n_c)
    n_devices = 1 + (rng.random(n_c) < 0.4).astype(int)

    # ---------------- merchants ----------------
    cat_w = np.array([v[2] for v in CATEGORIES.values()])
    m_cat = rng.choice(len(CATEGORY_NAMES), n_m, p=cat_w / cat_w.sum())
    m_online_only = rng.random(n_m) < np.array([CATEGORIES[CATEGORY_NAMES[c]][1] for c in m_cat])
    m_city = rng.integers(0, n_cities, n_m)
    m_lat = city_lat[m_city] + rng.normal(0, 0.05, n_m)
    m_lon = city_lon[m_city] + rng.normal(0, 0.05, n_m)
    m_pop = rng.pareto(1.5, n_m) + 0.2
    cat_mu = np.array([CATEGORIES[c][0] for c in CATEGORY_NAMES])

    physical = np.flatnonzero(~m_online_only)
    ring_pool = physical[np.isin(m_cat[physical], [CATEGORY_NAMES.index(c) for c in
                                                   ("electronics", "jewelry", "fashion")])]
    rings = rng.choice(ring_pool, size=min(2 * cfg.ring_size, len(ring_pool)), replace=False)
    ring_a, ring_b = rings[: cfg.ring_size], rings[cfg.ring_size:]
    m_pop[rings] = 0.3  # rings are small shops with some legit traffic

    city_physical = [physical[m_city[physical] == c] for c in range(n_cities)]
    online_idx = np.flatnonzero(m_online_only)
    pop_p = m_pop / m_pop.sum()

    def _pick(cands: np.ndarray, k: int) -> np.ndarray:
        w = m_pop[cands]
        return np.asarray(rng.choice(cands, size=k, p=w / w.sum()))

    n_fav = 12
    favorites = np.empty((n_c, n_fav), dtype=np.int64)
    for c in range(n_c):
        local = city_physical[home[c]]
        favorites[c, :9] = _pick(local, 9) if len(local) else _pick(physical, 9)
        favorites[c, 9:] = _pick(online_idx, 3)

    # ---------------- legit transactions ----------------
    counts = rng.poisson(rate * cfg.n_days)
    cust = np.repeat(np.arange(n_c), counts)
    n = len(cust)
    day = rng.integers(0, cfg.n_days, n)
    hour = rng.choice(24, n, p=HOUR_PROBS)
    ts_us = (start_us + day * US_PER_DAY + hour * 3600 * US_PER_SEC
             + rng.integers(0, 3600 * US_PER_SEC, n))
    drifted = (day >= cfg.drift_start_day) if cfg.drift_start_day is not None else np.zeros(n, bool)

    use_fav = rng.random(n) < 0.85
    merchant = np.where(use_fav, favorites[cust, rng.integers(0, n_fav, n)], rng.choice(n_m, n, p=pop_p))
    p_card_present = np.where(drifted, 0.30, 0.70)
    # a physical shop in another city can only be used online (unless the customer travels there, below)
    remote = m_city[merchant] != home[cust]
    is_online = (m_online_only[merchant] | remote | (rng.random(n) > p_card_present)).astype(np.int8)

    # legit travel: 8% of customers spend 3-8 days in another city; physical spend happens there
    travellers = np.flatnonzero(rng.random(n_c) < 0.08)
    trip_city = np.full(n_c, -1)
    trip_start = np.zeros(n_c, dtype=np.int64)
    trip_len = np.zeros(n_c, dtype=np.int64)
    for tc in travellers:
        trip_city[tc] = (home[tc] + rng.integers(1, n_cities)) % n_cities
        trip_start[tc] = rng.integers(0, max(cfg.n_days - 8, 1))
        trip_len[tc] = rng.integers(3, 9)
    on_trip = (trip_city[cust] >= 0) & (day >= trip_start[cust]) & (day < trip_start[cust] + trip_len[cust])
    for city in range(n_cities):
        here = np.flatnonzero(on_trip & (trip_city[cust] == city) & (is_online == 0))
        if len(here) and len(city_physical[city]):
            merchant[here] = rng.choice(city_physical[city], len(here))

    # devices: online txns use one of the customer's devices; 6% upgrade their phone mid-period
    upgrade_day = np.where(rng.random(n_c) < 0.06, rng.integers(0, cfg.n_days, n_c), cfg.n_days + 1)
    dev_k = rng.integers(0, 2, n) % n_devices[cust]
    device = np.empty(n, dtype=object)
    upgraded = day >= upgrade_day[cust]
    fresh = rng.random(n) < 0.04  # new browser / cleared cookies: a legit never-seen device id
    for i in range(n):
        c = cust[i]
        if is_online[i]:
            if fresh[i]:
                device[i] = f"d{c:05d}x{i}"
            else:
                device[i] = f"d{c:05d}n" if upgraded[i] else f"d{c:05d}{dev_k[i]}"
        else:
            device[i] = f"pos{merchant[i]:04d}"

    # Locations are what an issuer sees: the terminal's fixed address for card-present, the IP
    # geolocation of the customer's home connection for online (identical across visits).
    lat = np.where(is_online == 1, home_lat[cust], m_lat[merchant])
    lon = np.where(is_online == 1, home_lon[cust], m_lon[merchant])
    trip_online = on_trip & (is_online == 1)
    lat[trip_online] = city_lat[trip_city[cust[trip_online]]]
    lon[trip_online] = city_lon[trip_city[cust[trip_online]]]
    # consumer VPNs: 4% of legit online traffic geolocates somewhere else entirely
    vpn = np.flatnonzero((is_online == 1) & (rng.random(n) < 0.04))
    anywhere = CITIES + FOREIGN
    pick = rng.integers(0, len(anywhere), len(vpn))
    lat[vpn] = np.array([anywhere[k][1] for k in pick]) + rng.normal(0, 0.05, len(vpn))
    lon[vpn] = np.array([anywhere[k][2] for k in pick]) + rng.normal(0, 0.05, len(vpn))

    amount = np.exp(rng.normal(cat_mu[m_cat[merchant]] + spend_scale[cust], 0.55))
    # app-store style micro-payments look like card testing; occasional splurges look like anomalies
    micro = (m_cat[merchant] == CATEGORY_NAMES.index("digital_goods")) & (rng.random(n) < 0.3)
    amount[micro] = rng.uniform(0.5, 5.0, int(micro.sum()))
    splurge = rng.random(n) < 0.015
    amount[splurge] *= rng.uniform(4, 12, int(splurge.sum()))
    amount = np.where(drifted, amount * 1.5, amount)
    amount = np.maximum(np.round(amount, 2), 0.5)

    legit = pd.DataFrame({
        "cust": cust, "merchant": merchant, "device": device, "ts_us": ts_us, "amount": amount,
        "is_online": is_online, "lat": lat, "lon": lon, "fraud_type": "",
    })

    # ---------------- fraud episodes ----------------
    rows = _Rows()
    fdev_counter = [0]

    def new_fraud_device() -> str:
        fdev_counter[0] += 1
        return f"f{fdev_counter[0]:06d}"

    def online_merchants(cats: tuple[str, ...]) -> np.ndarray:
        idx = [CATEGORY_NAMES.index(c) for c in cats]
        cands = np.flatnonzero(np.isin(m_cat, idx) & m_online_only)
        return cands if len(cands) else np.flatnonzero(np.isin(m_cat, idx))

    digital = online_merchants(("digital_goods",))
    cashout = online_merchants(("electronics", "jewelry", "travel"))
    all_far = CITIES + FOREIGN

    def far_location(c: int) -> tuple[float, float]:
        while True:
            name, la, lo = all_far[rng.integers(0, len(all_far))]
            if name != CITIES[home[c]][0]:
                return la + rng.normal(0, 0.05), lo + rng.normal(0, 0.05)

    def near_home(c: int) -> tuple[float, float]:
        return home_lat[c] + rng.normal(0, 0.1), home_lon[c] + rng.normal(0, 0.1)

    segments: list[tuple[int, int, FraudRates, bool]] = []
    if cfg.drift_start_day is None or cfg.drift_start_day >= cfg.n_days:
        segments.append((0, cfg.n_days, cfg.rates, False))
    else:
        segments.append((0, cfg.drift_start_day, cfg.rates, False))
        segments.append((cfg.drift_start_day, cfg.n_days, cfg.drift_rates, True))

    scale = n_c / 1000.0
    for seg_start, seg_end, rates, post in segments:
        seg_days = seg_end - seg_start

        def starts(r: float, seg_start: int = seg_start, seg_days: int = seg_days) -> np.ndarray:
            k = rng.poisson(r * scale * seg_days)
            return np.asarray(start_us + seg_start * US_PER_DAY + rng.integers(0, seg_days * US_PER_DAY, k))

        for t0 in starts(rates.card_testing):
            c = int(rng.integers(0, n_c))
            dev = new_fraud_device()
            la, lo = near_home(c) if post else far_location(c)
            slow = 20.0 if rng.random() < 0.3 else 1.0  # some testers pace themselves
            t = int(t0)
            for _ in range(int(rng.integers(3, 9) if post else rng.integers(4, 13))):
                t += int(rng.exponential(25 * 60 if post else 90 * slow) * US_PER_SEC) + 1
                amt = rng.uniform(8, 30) if post else rng.uniform(0.5, 4.99)
                rows.add(cust=c, merchant=int(rng.choice(digital)), device=dev, ts_us=t, amount=round(amt, 2),
                         is_online=1, lat=la, lon=lo, fraud_type="card_testing")
            for _ in range(int(rng.integers(1, 3))):
                t += int(rng.exponential(40 * 60) * US_PER_SEC) + 1
                amt = float(np.exp(rng.normal(np.log(300 if post else 450), 0.5)))
                rows.add(cust=c, merchant=int(rng.choice(cashout)), device=dev, ts_us=t, amount=round(amt, 2),
                         is_online=1, lat=la, lon=lo, fraud_type="card_testing")

        for t0 in starts(rates.account_takeover):
            c = int(rng.integers(0, n_c))
            # session hijack / device spoofing: the victim's own device id. After the drift most takeovers
            # come this way (and through residential proxies), so "new device" and "geo jump" go quiet.
            hijack = rng.random() < (0.75 if post else 0.35)
            dev = f"d{c:05d}0" if hijack else new_fraud_device()
            if post and hijack:
                # Adapted attackers blend in: the victim's device and home geolocation, the victim's own
                # online merchants, amounts only modestly above normal. What is left is the burst.
                la, lo = float(home_lat[c]), float(home_lon[c])
                t = int(t0)
                for _ in range(int(rng.integers(3, 8))):
                    t += int(rng.exponential(20 * 60) * US_PER_SEC) + 1
                    m = int(favorites[c, rng.integers(9, n_fav)])
                    amt = float(np.exp(cat_mu[m_cat[m]] + spend_scale[c])) * rng.uniform(1.5, 3.0)
                    rows.add(cust=c, merchant=m, device=dev, ts_us=t, amount=round(amt, 2), is_online=1,
                             lat=la, lon=lo, fraud_type="account_takeover")
                continue
            la, lo = near_home(c) if (post or hijack) else far_location(c)
            typical = float(np.exp(4.2 + spend_scale[c]))
            t = int(t0)
            for _ in range(int(rng.integers(2, 6))):
                t += int(rng.exponential(30 * 60) * US_PER_SEC) + 1
                amt = float(np.exp(rng.normal(np.log(typical * 3.0), 0.6)))
                rows.add(cust=c, merchant=int(rng.choice(cashout)), device=dev, ts_us=t, amount=round(amt, 2),
                         is_online=1, lat=la, lon=lo, fraud_type="account_takeover")

        ring = ring_b if post else ring_a
        for t0 in starts(rates.collusion):
            m = int(rng.choice(ring))
            for c in rng.choice(n_c, size=int(rng.integers(5, 16)), replace=False):
                for _ in range(int(rng.integers(1, 3))):
                    d = int(rng.integers(0, 3))
                    if post:
                        hr = int(rng.integers(9, 22))
                        amt = round(float(np.exp(rng.normal(np.log(180), 0.4))), 2)
                    else:
                        hr = int(rng.integers(0, 5))
                        amt = float(rng.choice([100, 150, 200, 250, 300, 500]))
                    t = (int(t0) // US_PER_DAY + d) * US_PER_DAY + hr * 3600 * US_PER_SEC + int(
                        rng.integers(0, 3600 * US_PER_SEC))
                    rows.add(cust=int(c), merchant=m, device=f"pos{m:04d}", ts_us=t, amount=amt, is_online=0,
                             lat=float(m_lat[m]), lon=float(m_lon[m]),
                             fraud_type="collusion")

        anomaly_cats = [CATEGORY_NAMES.index("electronics"), CATEGORY_NAMES.index("jewelry")]
        for t0 in starts(rates.amount_anomaly):
            c = int(rng.integers(0, n_c))
            local = city_physical[home[c]]
            local = local[np.isin(m_cat[local], anomaly_cats)]
            if not len(local):
                continue
            t = int(t0)
            for _ in range(int(rng.integers(1, 4))):
                t += int(rng.exponential(2 * 3600) * US_PER_SEC) + 1
                m = int(rng.choice(local))
                typical = float(np.exp(cat_mu[m_cat[m]] + spend_scale[c]))
                rows.add(cust=c, merchant=m, device=f"pos{m:04d}", ts_us=t,
                         amount=round(typical * rng.uniform(3, 10), 2), is_online=0,
                         lat=float(m_lat[m]), lon=float(m_lon[m]),
                         fraud_type="amount_anomaly")

    fraud = pd.DataFrame(rows.cols)
    end_us = start_us + cfg.n_days * US_PER_DAY
    fraud = fraud[fraud["ts_us"] < end_us]
    df = pd.concat([legit, fraud], ignore_index=True)

    # Sort and make timestamps strictly increasing (1 microsecond tie-break) so "strictly before t"
    # is unambiguous for both the offline and the online feature implementations.
    df = df.sort_values("ts_us", kind="stable").reset_index(drop=True)
    t = df["ts_us"].to_numpy(np.int64)
    idx = np.arange(len(t), dtype=np.int64)
    df["ts_us"] = np.maximum.accumulate(t - idx) + idx

    # friendly fraud: a small share of genuine purchases is later disputed. Unlearnable label noise
    # that caps achievable precision, as in real chargeback data.
    friendly = (df["fraud_type"] == "").to_numpy() & (rng.random(len(df)) < 0.0012)
    df.loc[friendly, "fraud_type"] = "friendly_fraud"
    is_fraud = (df["fraud_type"] != "").astype(np.int8).to_numpy()
    delay_days = 1.0 + rng.exponential(cfg.label_delay_mean_days, len(df))
    label_us = df["ts_us"].to_numpy(np.int64) + (np.minimum(delay_days, 60.0) * US_PER_DAY).astype(np.int64)

    mi = df["merchant"].to_numpy()
    out = pd.DataFrame({
        "txn_id": [f"t{i:08d}" for i in range(len(df))],
        "ts": pd.to_datetime(df["ts_us"].to_numpy(np.int64), unit="us"),
        "customer_id": [f"c{c:05d}" for c in df["cust"]],
        "card_id": [f"card{c:05d}" for c in df["cust"]],
        "merchant_id": [f"m{m:04d}" for m in mi],
        "merchant_category": [CATEGORY_NAMES[k] for k in m_cat[mi]],
        "device_id": df["device"].astype(str).to_numpy(),
        "amount": df["amount"].astype(float).to_numpy(),
        "is_online": df["is_online"].astype(np.int8).to_numpy(),
        "lat": df["lat"].astype(float).round(5).to_numpy(),
        "lon": df["lon"].astype(float).round(5).to_numpy(),
        "is_fraud": is_fraud,
        "fraud_type": df["fraud_type"].replace("", "none").to_numpy(),
        "label_ts": pd.to_datetime(np.where(is_fraud == 1, label_us, np.iinfo(np.int64).min), unit="us"),
    })
    out.loc[out["is_fraud"] == 0, "label_ts"] = pd.NaT
    labels = out.loc[out["is_fraud"] == 1, ["txn_id", "card_id", "merchant_id", "label_ts"]].reset_index(drop=True)
    return GeneratedData(transactions=out, labels=labels, config=cfg)


def labels_as_of(txns: pd.DataFrame, as_of: pd.Timestamp) -> pd.Series:
    """Labels *observed* at ``as_of``: a fraud counts only once its chargeback has arrived."""
    return ((txns["is_fraud"] == 1) & (txns["label_ts"] <= as_of)).astype(np.int8)


def label_events_as_of(labels: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    return labels[labels["label_ts"] <= as_of].reset_index(drop=True)


def load(data_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    return (pd.read_parquet(data_dir / "transactions.parquet"), pd.read_parquet(data_dir / "labels.parquet"))
