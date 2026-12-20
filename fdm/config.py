"""Typed configuration loaded from environment variables (12-factor, prefix ``FDM_``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="FDM_", extra="ignore")

    env: Literal["dev", "test", "prod"] = "dev"
    service_name: str = "fraud-detection-mlops"

    # --- Local working directory for generated data, offline feature store, bundles and reports.
    work_dir: Path = Path(".fdm")

    # --- Tracking + registry. "mlflow" uses MLflow (sqlite locally, Postgres-backed server in compose);
    # "local" is a JSON-indexed directory registry with the same contract (tests, air-gapped runs).
    registry_backend: Literal["mlflow", "local"] = "mlflow"
    mlflow_tracking_uri: str = ""  # empty -> sqlite:///<work_dir>/mlflow.db
    mlflow_experiment: str = "fraud-detection"
    registered_model_name: str = "fraud-detector"

    # --- Cost model used for threshold selection and evaluation (all in USD).
    chargeback_fee: float = 15.0
    review_cost: float = 4.0
    false_decline_cost: float = 12.0
    alerts_per_day: float = 60.0
    decline_precision: float = 0.90

    # --- Label delay: a transaction's label is trusted only once this many days have passed.
    label_maturity_days: int = 21

    # --- Promotion gate
    gate_min_pr_auc_gain: float = 0.0
    gate_min_cost_reduction_pct: float = 0.0
    gate_floor_pr_auc: float = 0.20

    # --- Serving
    shadow_enabled: bool = True
    shadow_alias: str = "challenger"  # registry alias scored in shadow mode ("previous" to watch the old champion)
    shadow_log_path: Path = Path("shadow_log.jsonl")
    online_warmup_path: str = ""  # optional parquet of recent transactions to replay into the online store
    top_reasons: int = 3
    admin_token: str = ""  # required in X-Admin-Token for POST /admin/reload when set

    # --- Analyst case notes. "fake" is deterministic and offline; "claude" calls the API.
    llm_provider: Literal["fake", "claude"] = "fake"
    llm_model: str = "claude-opus-5-5"
    llm_effort: Effort = "low"
    llm_max_tokens: int = 2000

    seed: int = 42

    def tracking_uri(self) -> str:
        if self.mlflow_tracking_uri:
            return self.mlflow_tracking_uri
        db = (self.work_dir / "mlflow.db").resolve().as_posix()
        return f"sqlite:///{db}"


@lru_cache
def get_settings() -> Settings:
    return Settings()
