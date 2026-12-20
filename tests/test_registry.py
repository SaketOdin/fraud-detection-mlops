"""One contract, two adapters (local directory and MLflow with a temporary sqlite backend)."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import numpy as np
import pytest

from fdm.features.definitions import FEATURE_NAMES
from fdm.registry.base import CHALLENGER, CHAMPION
from fdm.registry.local import LocalRegistry


def _local(tmp: Path):
    return LocalRegistry(tmp / "reg"), None


def _mlflow(tmp: Path):
    from fdm.registry.mlflow_backend import MlflowRegistry, MlflowTracker

    uri = f"sqlite:///{(tmp / 'mlflow.db').as_posix()}"
    return MlflowRegistry(uri), MlflowTracker(uri, "test-exp", artifact_root=tmp / "artifacts")


def _mlflow_postgres(tmp: Path):
    """MLflow with a real Postgres backend (dev container / CI service); skipped elsewhere."""
    url = os.environ.get("FDM_TEST_POSTGRES_URL")
    if not url:
        pytest.skip("FDM_TEST_POSTGRES_URL not set")
    from fdm.registry.mlflow_backend import MlflowRegistry, MlflowTracker

    suffix = uuid.uuid4().hex[:8]  # the database outlives the test: use fresh names
    return (MlflowRegistry(url, name=f"fraud-detector-{suffix}"),
            MlflowTracker(url, f"test-exp-{suffix}", artifact_root=tmp / "artifacts"))


@pytest.mark.parametrize(
    "factory",
    [_local, pytest.param(_mlflow, marks=pytest.mark.slow), pytest.param(_mlflow_postgres, marks=pytest.mark.slow)],
    ids=["local", "mlflow-sqlite", "mlflow-postgres"],
)
def test_registry_contract(tmp_path, trained, small_features, factory):
    reg, tracker = factory(tmp_path)
    X = small_features[FEATURE_NAMES].to_numpy(float)[:300]
    versions = []
    for kind in ("logreg", "lgbm"):
        b = trained.bundles[kind]
        path = b.save(tmp_path / kind / "bundle.joblib")
        run_id = tracker.log_training(b, path) if tracker else None
        versions.append(reg.register(b, path, run_id))
    assert [v.version for v in versions] == ["1", "2"]
    assert reg.get_by_alias(CHAMPION) is None

    reg.set_alias(CHAMPION, "1")
    reg.set_alias(CHALLENGER, "2")
    champ = reg.get_by_alias(CHAMPION)
    assert champ is not None and champ.version == "1" and CHAMPION in champ.aliases
    assert champ.model_id == trained.bundles["logreg"].model_id
    loaded = reg.load_bundle(champ)
    np.testing.assert_allclose(loaded.predict_proba(X), trained.bundles["logreg"].predict_proba(X))

    reg.set_alias(CHAMPION, "2")
    reg.delete_alias(CHALLENGER)
    assert reg.get_by_alias(CHALLENGER) is None
    assert reg.get_by_alias(CHAMPION).version == "2"
    reg.set_tag("2", "gate", "promoted")
    assert reg.get_version("2").tags["gate"] == "promoted"
    reg.attach_model_card("2", "# card")
    assert [v.version for v in reg.list_versions()] == ["1", "2"]


def test_local_registry_rejects_unknown_versions(tmp_path):
    reg = LocalRegistry(tmp_path)
    with pytest.raises(KeyError):
        reg.set_alias(CHAMPION, "7")
