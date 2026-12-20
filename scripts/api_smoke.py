"""Replay held-out transactions through the scoring API (in-process) and report latency.

Loads champion + challenger from the workspace registry, warms the online store with history
before a cutoff, then sends the next N transactions to ``POST /score`` (and delayed labels to
``POST /labels`` as they arrive). Prints latency percentiles, decision mix and the shadow summary.

    python scripts/api_smoke.py --work-dir .fdm-demo --n 2000
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

from fdm.config import Settings
from fdm.features.online import InMemoryOnlineStore, replay
from fdm.serving.api import create_app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", default=".fdm-demo")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--holdout-days", type=int, default=10)
    ap.add_argument("--shadow-alias", default="previous", help="registry alias to score in shadow mode")
    args = ap.parse_args()

    wd = Path(args.work_dir)
    txns = pd.read_parquet(wd / "data" / "transactions.parquet")
    labels = pd.read_parquet(wd / "data" / "labels.parquet")
    cutoff = txns["ts"].max() - pd.Timedelta(days=args.holdout_days)
    history, future = txns[txns["ts"] < cutoff], txns[txns["ts"] >= cutoff].head(args.n)

    store = InMemoryOnlineStore()
    t0 = time.perf_counter()
    replay(store, history, labels[labels["label_ts"] < cutoff])
    warm_s = time.perf_counter() - t0

    settings = Settings(work_dir=wd, shadow_log_path=wd / "reports" / "shadow_smoke.jsonl",
                        shadow_alias=args.shadow_alias)
    app = create_app(settings, store=store)
    pending = labels[(labels["label_ts"] >= cutoff)].sort_values("label_ts")
    latencies: list[float] = []
    wall: list[float] = []
    decisions: dict[str, int] = {}
    flagged_fraud = 0
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 200, client.get("/readyz").json()
        j = 0
        for row in future.itertuples(index=False):
            due = []
            while j < len(pending) and pending.iloc[j]["label_ts"] < row.ts:
                lab = pending.iloc[j]
                due.append({"txn_id": lab["txn_id"], "merchant_id": lab["merchant_id"],
                            "label_ts": lab["label_ts"].isoformat()})
                j += 1
            if due:
                client.post("/labels", json={"labels": due})
            body = {"txn_id": row.txn_id, "ts": row.ts.isoformat(), "card_id": row.card_id,
                    "device_id": row.device_id, "merchant_id": row.merchant_id,
                    "merchant_category": row.merchant_category, "amount": float(row.amount),
                    "is_online": bool(row.is_online), "lat": float(row.lat), "lon": float(row.lon)}
            s = time.perf_counter()
            out = client.post("/score", json=body).json()
            wall.append((time.perf_counter() - s) * 1e3)
            latencies.append(out["latency_ms"])
            decisions[out["decision"]] = decisions.get(out["decision"], 0) + 1
            flagged_fraud += int(out["decision"] != "approve" and row.is_fraud == 1)
        example = future[future["is_fraud"] == 1].head(1)
        explain = None
        if len(example):
            r = example.iloc[0]
            explain = client.post("/explain", json={
                "txn_id": r["txn_id"], "ts": r["ts"].isoformat(), "card_id": r["card_id"],
                "device_id": r["device_id"], "merchant_id": r["merchant_id"],
                "merchant_category": r["merchant_category"], "amount": float(r["amount"]),
                "is_online": bool(r["is_online"]), "lat": float(r["lat"]), "lon": float(r["lon"])}).json()
        shadow = client.get("/shadow/summary").json()
        model = client.get("/model").json()

    lat = np.array(latencies)
    w = np.array(wall)
    print(json.dumps({
        "synthetic": True,
        "champion": model["champion"]["model_id"], "challenger": model.get("challenger", {}).get("model_id"),
        "warmup": {"transactions": len(history), "seconds": round(warm_s, 2)},
        "requests": len(future),
        "server_latency_ms": {"p50": round(float(np.percentile(lat, 50)), 3),
                              "p95": round(float(np.percentile(lat, 95)), 3),
                              "p99": round(float(np.percentile(lat, 99)), 3)},
        "client_wall_ms": {"p50": round(float(np.percentile(w, 50)), 3), "p95": round(float(np.percentile(w, 95)), 3)},
        "decisions": decisions,
        "fraud_in_sample": int(future["is_fraud"].sum()), "fraud_flagged": flagged_fraud,
        "shadow": shadow,
        "explain_example": explain,
    }, indent=2, default=str))


if __name__ == "__main__":
    main()
