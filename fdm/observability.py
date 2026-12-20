"""Structured logging and Prometheus metrics."""

from __future__ import annotations

import logging
import sys

import structlog
from prometheus_client import Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0)

REQUESTS = Counter("fdm_http_requests_total", "HTTP requests", ["route", "status"])
SCORE_LATENCY = Histogram(
    "fdm_score_seconds", "End-to-end /score latency (features + model + explanation)",
    buckets=LATENCY_BUCKETS,
)
FEATURE_LATENCY = Histogram(
    "fdm_online_features_seconds", "Online feature computation latency", buckets=LATENCY_BUCKETS
)
MODEL_LATENCY = Histogram("fdm_model_seconds", "Model inference latency", buckets=LATENCY_BUCKETS)
DECISIONS = Counter("fdm_decisions_total", "Decisions returned", ["decision", "model_version"])
SCORES = Histogram(
    "fdm_score", "Calibrated fraud probability (champion)",
    buckets=(0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 0.8, 1.0),
)
SHADOW_SCORES = Counter("fdm_shadow_scored_total", "Transactions scored by the shadow challenger")
SHADOW_DISAGREEMENTS = Counter(
    "fdm_shadow_disagreements_total", "Champion vs challenger decision disagreements",
    ["champion", "challenger"],
)
LABELS_INGESTED = Counter("fdm_labels_ingested_total", "Delayed fraud labels ingested into the online store")
MODEL_INFO = Gauge("fdm_model_loaded", "Loaded model version (value is always 1)", ["role", "version"])


class _StderrLogger:
    """Writes to whatever ``sys.stderr`` is *now*, so logs never pollute CLI stdout (JSON output)."""

    def msg(self, message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    log = debug = info = warning = warn = error = critical = exception = fatal = msg


def _stderr_factory(*_: object) -> _StderrLogger:
    return _StderrLogger()


def configure_logging(env: str) -> None:
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    renderer = (
        structlog.processors.JSONRenderer()
        if env == "prod"
        else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            renderer,
        ],
        logger_factory=_stderr_factory,
    )
