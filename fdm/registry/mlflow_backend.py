"""MLflow adapters: experiment tracking and the model registry (aliases, tags, model cards).

Locally the backend is sqlite (``sqlite:///.fdm/mlflow.db``) with artifacts next to it; in
docker-compose it is an MLflow server backed by Postgres. The bundle is logged as a run artifact
and the registered version points at it, so the registry stays the single source of truth for
which bytes serve traffic.
"""

from __future__ import annotations

import contextlib
import os
import tempfile
from pathlib import Path
from typing import Any

from fdm.registry.base import ModelVersion
from fdm.training.models import ModelBundle

ARTIFACT_DIR = "model"


def _mlflow() -> Any:
    os.environ.setdefault("MLFLOW_ENABLE_ARTIFACTS_PROGRESS_BAR", "false")
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    import mlflow  # lazy: importing mlflow costs seconds; serving with the local registry never pays it

    return mlflow


def _flatten(prefix: str, d: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(f"{key}.", v))
        else:
            out[key] = v
    return out


class MlflowTracker:
    def __init__(self, tracking_uri: str, experiment: str, artifact_root: Path | None = None) -> None:
        self.tracking_uri = tracking_uri
        self.experiment = experiment
        self.artifact_root = artifact_root

    def _experiment_id(self) -> str:
        mlflow = _mlflow()
        client = mlflow.MlflowClient(tracking_uri=self.tracking_uri)
        exp = client.get_experiment_by_name(self.experiment)
        if exp is not None:
            return str(exp.experiment_id)
        location = self.artifact_root.resolve().as_uri() if self.artifact_root else None
        return str(client.create_experiment(self.experiment, artifact_location=location))

    def log_training(
        self, bundle: ModelBundle, bundle_path: Path, extra: dict[str, object] | None = None
    ) -> str | None:
        mlflow = _mlflow()
        mlflow.set_tracking_uri(self.tracking_uri)
        with mlflow.start_run(run_name=bundle.model_id, experiment_id=self._experiment_id()) as run:
            params = _flatten("", {"kind": bundle.kind, "feature_version": bundle.feature_version,
                                   **bundle.params, "cost": bundle.cost.to_dict(),
                                   "thresholds": bundle.thresholds.to_dict(), **(extra or {})})
            mlflow.log_params({k: str(v)[:500] for k, v in params.items()})
            for split, metrics in bundle.metrics.items():
                mlflow.log_metrics({f"{split}_{k}": float(v) for k, v in metrics.items()})
            mlflow.set_tags({"model_id": bundle.model_id, "kind": bundle.kind, "synthetic_data": "true",
                             **{f"window.{k}": v for k, v in bundle.window.items()}})
            mlflow.log_artifact(str(bundle_path), artifact_path=ARTIFACT_DIR)
            mlflow.log_dict(bundle.summary(), f"{ARTIFACT_DIR}/summary.json")
            mlflow.log_dict({"global_importance": bundle.global_importance}, f"{ARTIFACT_DIR}/importance.json")
            return str(run.info.run_id)


class MlflowRegistry:
    def __init__(self, tracking_uri: str, name: str = "fraud-detector") -> None:
        self.tracking_uri = tracking_uri
        self.name = name
        self._client: Any = None

    @property
    def client(self) -> Any:
        if self._client is None:
            mlflow = _mlflow()
            self._client = mlflow.MlflowClient(tracking_uri=self.tracking_uri, registry_uri=self.tracking_uri)
        return self._client

    def _ensure_model(self) -> None:
        mlflow = _mlflow()
        try:
            self.client.get_registered_model(self.name)
        except mlflow.exceptions.MlflowException:
            self.client.create_registered_model(
                self.name, description="Card-fraud classifier (synthetic data). Aliases: champion, challenger.")

    def _to_mv(self, mv: Any) -> ModelVersion:
        return ModelVersion(
            name=self.name, version=str(mv.version), model_id=str(mv.tags.get("model_id", "")),
            source=str(mv.source), run_id=mv.run_id, aliases=tuple(sorted(getattr(mv, "aliases", []) or [])),
            tags=dict(mv.tags),
        )

    def register(self, bundle: ModelBundle, bundle_path: Path, run_id: str | None) -> ModelVersion:
        if run_id is None:
            raise ValueError("MLflow registry needs the training run id (log the run with MlflowTracker first)")
        self._ensure_model()
        run = self.client.get_run(run_id)
        source = f"{run.info.artifact_uri}/{ARTIFACT_DIR}"
        mv = self.client.create_model_version(
            name=self.name, source=source, run_id=run_id,
            tags={"model_id": bundle.model_id, "kind": bundle.kind, "feature_version": bundle.feature_version,
                  "bundle_file": bundle_path.name},
            description=f"{bundle.kind} trained {bundle.created_at}; test PR-AUC "
                        f"{bundle.metrics.get('test', {}).get('pr_auc', 0):.4f} (synthetic data)",
        )
        return self._to_mv(self.client.get_model_version(self.name, mv.version))

    def attach_model_card(self, version: str, card_markdown: str) -> None:
        mv = self.get_version(version)
        if mv.run_id:
            self.client.log_text(mv.run_id, card_markdown, f"{ARTIFACT_DIR}/MODEL_CARD_v{version}.md")
        self.client.update_model_version(self.name, version, description=card_markdown[:4900])

    def set_alias(self, alias: str, version: str) -> None:
        self.client.set_registered_model_alias(self.name, alias, version)

    def delete_alias(self, alias: str) -> None:
        mlflow = _mlflow()
        with contextlib.suppress(mlflow.exceptions.MlflowException):
            self.client.delete_registered_model_alias(self.name, alias)

    def get_by_alias(self, alias: str) -> ModelVersion | None:
        mlflow = _mlflow()
        try:
            return self._to_mv(self.client.get_model_version_by_alias(self.name, alias))
        except mlflow.exceptions.MlflowException:
            return None

    def get_version(self, version: str) -> ModelVersion:
        return self._to_mv(self.client.get_model_version(self.name, version))

    def list_versions(self) -> list[ModelVersion]:
        mlflow = _mlflow()
        try:
            found = self.client.search_model_versions(f"name='{self.name}'")
        except mlflow.exceptions.MlflowException:
            return []
        return sorted((self._to_mv(m) for m in found), key=lambda m: int(m.version))

    def set_tag(self, version: str, key: str, value: str) -> None:
        self.client.set_model_version_tag(self.name, version, key, value)

    def load_bundle(self, mv: ModelVersion) -> ModelBundle:
        mlflow = _mlflow()
        fname = mv.tags.get("bundle_file", "bundle.joblib")
        with tempfile.TemporaryDirectory() as tmp:
            local = mlflow.artifacts.download_artifacts(
                artifact_uri=f"{mv.source}/{fname}", dst_path=tmp, tracking_uri=self.tracking_uri)
            return ModelBundle.load(Path(local))
