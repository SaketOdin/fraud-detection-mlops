"""FastAPI scoring service.

* loads the ``champion`` (and, with shadow mode on, the ``challenger``) from the registry;
* ``POST /score``: online features -> calibrated score -> approve/review/decline + top SHAP reasons;
  the challenger scores the same features in a background task and is only logged;
* ``POST /labels``: delayed chargebacks feed merchant risk in the online store;
* ``POST /explain``: same as /score without updating state, plus an analyst case note (fake LLM by
  default, Claude when ``FDM_LLM_PROVIDER=claude``);
* ``/healthz``, ``/readyz``, ``/model``, ``/shadow/summary``, ``/metrics`` (Prometheus),
  ``POST /admin/reload``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pandas as pd
import structlog
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from fdm import __version__
from fdm.config import Settings, get_settings
from fdm.features.online import InMemoryOnlineStore, OnlineFeatureStore, TxnEvent, replay
from fdm.llm.case_notes import CaseContext, CaseNoteWriter, make_writer
from fdm.observability import LABELS_INGESTED, MODEL_INFO, REQUESTS, SCORE_LATENCY, configure_logging
from fdm.registry.base import CHALLENGER, CHAMPION
from fdm.serving.schemas import ExplainResponse, LabelBatch, Reason, ScoreRequest, ScoreResponse
from fdm.serving.scorer import LoadedModel, Scorer, ShadowLog

log = structlog.get_logger()


def _to_event(req: ScoreRequest) -> TxnEvent:
    return TxnEvent(
        txn_id=req.txn_id, ts_us=TxnEvent.from_datetime(req.ts), card_id=req.card_id, device_id=req.device_id,
        merchant_id=req.merchant_id, merchant_category=req.merchant_category, amount=req.amount,
        is_online=int(req.is_online), lat=req.lat, lon=req.lon,
    )


def load_models(settings: Settings) -> tuple[LoadedModel | None, LoadedModel | None]:
    from fdm.pipeline.steps import make_registry

    reg = make_registry(settings)
    champ = chall = None
    mv = reg.get_by_alias(CHAMPION)
    if mv is not None:
        champ = LoadedModel(reg.load_bundle(mv), mv.version, CHAMPION)
    if settings.shadow_enabled:
        cv = reg.get_by_alias(settings.shadow_alias)
        if cv is not None and (champ is None or cv.version != champ.version):
            chall = LoadedModel(reg.load_bundle(cv), cv.version, settings.shadow_alias)
    return champ, chall


def warm_store(store: OnlineFeatureStore, settings: Settings) -> int:
    if not settings.online_warmup_path:
        return 0
    path = Path(settings.online_warmup_path)
    txns = pd.read_parquet(path)
    labels_path = path.with_name("labels.parquet")
    labels = pd.read_parquet(labels_path) if labels_path.exists() else None
    replay(store, txns, labels)
    return len(txns)


def create_app(settings: Settings | None = None, champion: LoadedModel | None = None,
               challenger: LoadedModel | None = None, store: OnlineFeatureStore | None = None,
               writer: CaseNoteWriter | None = None, load_from_registry: bool = True) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.env)
    app = FastAPI(title="fraud-detection-mlops", version=__version__,
                  description="Card-fraud scoring (synthetic-data portfolio project).")
    state: dict[str, Any] = {"scorer": None, "load_error": None}
    online = store if store is not None else InMemoryOnlineStore()
    shadow_log = ShadowLog(settings.shadow_log_path if settings.shadow_enabled else None)
    case_writer = writer or make_writer(settings.llm_provider, settings.llm_model, settings.llm_effort,
                                        settings.llm_max_tokens)

    def install(champ: LoadedModel | None, chall: LoadedModel | None) -> None:
        if champ is None:
            state["scorer"] = None
            return
        state["scorer"] = Scorer(champ, online, chall if settings.shadow_enabled else None, shadow_log,
                                 top_k=settings.top_reasons)
        MODEL_INFO.clear()
        MODEL_INFO.labels(role=CHAMPION, version=champ.version).set(1)
        if chall is not None:
            MODEL_INFO.labels(role=CHALLENGER, version=chall.version).set(1)
        log.info("models_loaded", champion=champ.version, challenger=chall.version if chall else None)

    def load() -> None:
        try:
            install(*load_models(settings))
            state["load_error"] = None if state["scorer"] else "no champion in the registry"
        except Exception as exc:  # keep serving health endpoints; readyz reports the problem
            state["load_error"] = f"{type(exc).__name__}: {exc}"
            log.error("model_load_failed", error=state["load_error"])

    if champion is not None:
        install(champion, challenger)
    elif load_from_registry:
        load()
    warmed = warm_store(online, settings)
    if warmed:
        log.info("online_store_warmed", transactions=warmed)

    def scorer() -> Scorer:
        sc = state["scorer"]
        if sc is None:
            REQUESTS.labels(route="/score", status="503").inc()
            raise HTTPException(503, detail=state["load_error"] or "model not loaded")
        return sc

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(response: Response) -> dict[str, Any]:
        if state["scorer"] is None:
            response.status_code = 503
            return {"ready": False, "reason": state["load_error"] or "model not loaded"}
        return {"ready": True}

    @app.get("/model")
    def model_info() -> dict[str, Any]:
        sc = scorer()
        out: dict[str, Any] = {"champion": {"version": sc.champion.version, **sc.champion.bundle.summary()}}
        if sc.challenger:
            out["challenger"] = {"version": sc.challenger.version, "model_id": sc.challenger.bundle.model_id,
                                 "mode": "shadow"}
        return out

    @app.post("/score", response_model=ScoreResponse)
    def score(req: ScoreRequest, background: BackgroundTasks) -> ScoreResponse:
        t0 = time.perf_counter()
        sc = scorer()
        res = sc.score(_to_event(req))
        if sc.challenger is not None:
            background.add_task(sc.shadow, res)
        latency = time.perf_counter() - t0
        SCORE_LATENCY.observe(latency)
        REQUESTS.labels(route="/score", status="200").inc()
        return ScoreResponse(
            txn_id=res.txn_id, score=round(res.score, 6), decision=res.decision,  # type: ignore[arg-type]
            reasons=[Reason(**r) for r in res.reasons], model_version=res.model_version, model_id=res.model_id,
            latency_ms=round(latency * 1e3, 3), shadow_scored=sc.challenger is not None,
        )

    @app.post("/labels")
    def labels(batch: LabelBatch) -> dict[str, int]:
        for ev in batch.labels:
            online.ingest_label(ev.merchant_id, TxnEvent.from_datetime(ev.label_ts))
        LABELS_INGESTED.inc(len(batch.labels))
        REQUESTS.labels(route="/labels", status="200").inc()
        return {"ingested": len(batch.labels)}

    @app.post("/explain", response_model=ExplainResponse)
    def explain(req: ScoreRequest) -> ExplainResponse:
        t0 = time.perf_counter()
        sc = scorer()
        res = sc.score(_to_event(req), ingest=False)
        note = case_writer.write(CaseContext(
            txn_id=req.txn_id, amount=req.amount, merchant_category=req.merchant_category, is_online=req.is_online,
            score=res.score, decision=res.decision, reasons=res.reasons, model_version=res.model_version,
        ))
        REQUESTS.labels(route="/explain", status="200").inc()
        return ExplainResponse(
            txn_id=res.txn_id, score=round(res.score, 6), decision=res.decision,  # type: ignore[arg-type]
            reasons=[Reason(**r) for r in res.reasons], model_version=res.model_version, model_id=res.model_id,
            latency_ms=round((time.perf_counter() - t0) * 1e3, 3), case_note=note.text,
            case_note_provider=note.provider, case_note_degraded=note.degraded,
        )

    @app.get("/shadow/summary")
    def shadow_summary() -> dict[str, Any]:
        return shadow_log.summary()

    @app.post("/admin/reload")
    def reload(x_admin_token: str | None = Header(default=None)) -> dict[str, Any]:
        if settings.admin_token and x_admin_token != settings.admin_token:
            raise HTTPException(401, detail="missing or wrong X-Admin-Token")
        load()
        sc = state["scorer"]
        return {"loaded": sc is not None, "error": state["load_error"],
                "champion": sc.champion.version if sc else None,
                "challenger": sc.challenger.version if sc and sc.challenger else None}

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    return app
