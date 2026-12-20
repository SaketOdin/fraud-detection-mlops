"""Ports for experiment tracking and the model registry.

Adapters: :mod:`fdm.registry.mlflow_backend` (MLflow tracking + registry; sqlite locally,
Postgres-backed server in docker-compose) and :mod:`fdm.registry.local` (a JSON-indexed directory,
same contract; used by tests and air-gapped runs). ``tests/test_registry.py`` runs the same
contract against both.

Aliases, not stages: ``champion`` serves traffic, ``challenger`` runs in shadow, ``previous`` is
the last champion (instant rollback = move ``champion`` back).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from fdm.training.models import ModelBundle

CHAMPION = "champion"
CHALLENGER = "challenger"
PREVIOUS = "previous"


@dataclass(frozen=True)
class ModelVersion:
    name: str
    version: str
    model_id: str
    source: str
    run_id: str | None = None
    aliases: tuple[str, ...] = ()
    tags: dict[str, str] = field(default_factory=dict)


class Tracker(Protocol):
    def log_training(
        self, bundle: ModelBundle, bundle_path: Path, extra: dict[str, object] | None = None
    ) -> str | None:
        """Log params/metrics/artifacts of one trained bundle; return the run id (if any)."""
        ...


class ModelRegistry(Protocol):
    name: str

    def register(self, bundle: ModelBundle, bundle_path: Path, run_id: str | None) -> ModelVersion: ...

    def attach_model_card(self, version: str, card_markdown: str) -> None: ...

    def set_alias(self, alias: str, version: str) -> None: ...

    def delete_alias(self, alias: str) -> None: ...

    def get_by_alias(self, alias: str) -> ModelVersion | None: ...

    def get_version(self, version: str) -> ModelVersion: ...

    def list_versions(self) -> list[ModelVersion]: ...

    def set_tag(self, version: str, key: str, value: str) -> None: ...

    def load_bundle(self, mv: ModelVersion) -> ModelBundle: ...


class NullTracker:
    def log_training(
        self, bundle: ModelBundle, bundle_path: Path, extra: dict[str, object] | None = None
    ) -> str | None:
        return None
