"""Online scoring: online features -> champion -> decision + SHAP reasons; challenger in shadow."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from fdm.features.definitions import DESCRIPTIONS, FEATURE_VERSION
from fdm.features.online import OnlineFeatureStore, TxnEvent
from fdm.observability import (
    DECISIONS,
    FEATURE_LATENCY,
    MODEL_LATENCY,
    SCORES,
    SHADOW_DISAGREEMENTS,
    SHADOW_SCORES,
)
from fdm.training.models import ModelBundle


@dataclass
class LoadedModel:
    bundle: ModelBundle
    version: str
    role: str

    def __post_init__(self) -> None:
        if self.bundle.feature_version != FEATURE_VERSION:
            raise ValueError(f"{self.role} v{self.version} was trained on features "
                             f"{self.bundle.feature_version}; this service computes {FEATURE_VERSION}")


@dataclass
class ScoreResult:
    txn_id: str
    score: float
    decision: str
    reasons: list[dict[str, Any]]
    model_version: str
    model_id: str
    features: dict[str, float] = field(default_factory=dict)
    timings_ms: dict[str, float] = field(default_factory=dict)


class ShadowLog:
    """Append-only JSONL of champion vs challenger outcomes (never acted on)."""

    def __init__(self, path: Path | None) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.records: list[dict[str, Any]] = []  # last N kept in memory for /shadow/summary
        self.max_records = 10_000

    def write(self, record: dict[str, Any]) -> None:
        with self._lock:
            self.records.append(record)
            if len(self.records) > self.max_records:
                self.records = self.records[-self.max_records:]
            if self.path is not None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record) + "\n")

    def summary(self) -> dict[str, Any]:
        with self._lock:
            recs = list(self.records)
        if not recs:
            return {"n": 0}
        agree = sum(r["champion_decision"] == r["challenger_decision"] for r in recs)
        return {
            "n": len(recs),
            "decision_agreement": round(agree / len(recs), 4),
            "mean_champion_score": round(float(np.mean([r["champion_score"] for r in recs])), 6),
            "mean_challenger_score": round(float(np.mean([r["challenger_score"] for r in recs])), 6),
            "challenger_flags": sum(r["challenger_decision"] != "approve" for r in recs),
            "champion_flags": sum(r["champion_decision"] != "approve" for r in recs),
        }


class Scorer:
    def __init__(self, champion: LoadedModel, store: OnlineFeatureStore, challenger: LoadedModel | None = None,
                 shadow_log: ShadowLog | None = None, top_k: int = 3) -> None:
        self.champion = champion
        self.challenger = challenger
        self.store = store
        self.shadow_log = shadow_log or ShadowLog(None)
        self.top_k = top_k
        self._lock = threading.Lock()  # the in-memory store is not thread-safe

    def _predict(self, model: LoadedModel, feats: dict[str, float]) -> tuple[float, str, np.ndarray]:
        x = np.array([feats[n] for n in model.bundle.feature_names], dtype=float)
        p = float(model.bundle.predict_proba(x.reshape(1, -1))[0])
        decision = str(model.bundle.decide(np.array([p]), np.array([feats["amount"]]))[0])
        return p, decision, x

    def score(self, txn: TxnEvent, ingest: bool = True) -> ScoreResult:
        t0 = time.perf_counter()
        with self._lock:
            feats = self.store.get_features(txn)
            if ingest:
                self.store.ingest_transaction(txn)
        t1 = time.perf_counter()
        p, decision, x = self._predict(self.champion, feats)
        t2 = time.perf_counter()
        reasons = [
            {**r, "description": DESCRIPTIONS.get(r["feature"], r["feature"])}
            for r in self.champion.bundle.reasons(x, k=self.top_k)
        ]
        t3 = time.perf_counter()
        FEATURE_LATENCY.observe(t1 - t0)
        MODEL_LATENCY.observe(t2 - t1)
        SCORES.observe(p)
        DECISIONS.labels(decision=decision, model_version=self.champion.version).inc()
        return ScoreResult(
            txn_id=txn.txn_id, score=p, decision=decision, reasons=reasons, model_version=self.champion.version,
            model_id=self.champion.bundle.model_id, features=feats,
            timings_ms={"features": (t1 - t0) * 1e3, "model": (t2 - t1) * 1e3, "explain": (t3 - t2) * 1e3},
        )

    def shadow(self, result: ScoreResult) -> dict[str, Any] | None:
        """Score the challenger on the *same* features; log only, never act."""
        if self.challenger is None:
            return None
        p, decision, _ = self._predict(self.challenger, result.features)
        record = {
            "txn_id": result.txn_id,
            "champion_version": self.champion.version, "champion_score": round(result.score, 6),
            "champion_decision": result.decision,
            "challenger_version": self.challenger.version, "challenger_score": round(p, 6),
            "challenger_decision": decision,
        }
        SHADOW_SCORES.inc()
        if decision != result.decision:
            SHADOW_DISAGREEMENTS.labels(champion=result.decision, challenger=decision).inc()
        self.shadow_log.write(record)
        return record
