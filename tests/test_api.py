from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from fdm.config import Settings
from fdm.features.online import InMemoryOnlineStore, replay
from fdm.llm.case_notes import FakeCaseNoteWriter
from fdm.serving.api import create_app
from fdm.serving.scorer import LoadedModel


def body(i: int = 1, **kw):
    base = {"txn_id": f"req{i}", "ts": "2026-03-20T10:00:00", "card_id": "card00001", "device_id": "dnew-1",
            "merchant_id": "m0007", "merchant_category": "electronics", "amount": 640.0, "is_online": True,
            "lat": 51.5, "lon": -0.1}
    return {**base, **kw}


@pytest.fixture
def client(tmp_path, trained, small_data):
    settings = Settings(env="test", shadow_log_path=tmp_path / "shadow.jsonl", registry_backend="local",
                        work_dir=tmp_path / "ws", admin_token="s3cret")
    store = InMemoryOnlineStore()
    replay(store, small_data.transactions.iloc[:3000], small_data.labels)
    app = create_app(settings, champion=LoadedModel(trained.bundles["lgbm"], "2", "champion"),
                     challenger=LoadedModel(trained.bundles["logreg"], "3", "challenger"), store=store,
                     writer=FakeCaseNoteWriter())
    with TestClient(app) as c:
        c.settings = settings  # type: ignore[attr-defined]
        yield c


def test_score_returns_decision_reasons_and_latency(client):
    r = client.post("/score", json=body())
    assert r.status_code == 200, r.text
    out = r.json()
    assert 0 <= out["score"] <= 1
    assert out["decision"] in {"approve", "review", "decline"}
    assert out["model_version"] == "2" and out["shadow_scored"] is True
    assert out["latency_ms"] > 0
    for reason in out["reasons"]:
        assert reason["contribution"] > 0 and reason["description"]


def test_state_updates_between_requests(client):
    first = client.post("/score", json=body(1, amount=1.0)).json()
    for i in range(2, 12):  # a card-testing burst from a fresh device
        last = client.post("/score", json=body(i, amount=1.0, ts=f"2026-03-20T10:{i:02d}:00")).json()
    assert last["score"] >= first["score"]


def test_shadow_challenger_is_logged_not_acted_on(client):
    for i in range(5):
        client.post("/score", json=body(i, ts=f"2026-03-21T09:0{i}:00"))
    s = client.get("/shadow/summary").json()
    assert s["n"] == 5 and 0 <= s["decision_agreement"] <= 1
    lines = client.settings.shadow_log_path.read_text().strip().splitlines()
    rec = json.loads(lines[-1])
    assert rec["champion_version"] == "2" and rec["challenger_version"] == "3"


def test_explain_adds_case_note_without_mutating_state(client):
    a = client.post("/explain", json=body(50)).json()
    b = client.post("/explain", json=body(50)).json()
    assert a["score"] == b["score"]  # read-only
    assert a["case_note_provider"] == "fake" and "$640.00" in a["case_note"]


def test_labels_validation_metrics_and_admin(client):
    label = {"txn_id": "x", "merchant_id": "m0007", "label_ts": "2026-03-01T00:00:00"}
    r = client.post("/labels", json={"labels": [label]})
    assert r.json() == {"ingested": 1}
    assert client.post("/score", json=body(amount=-5)).status_code == 422
    assert client.post("/score", json=body(lat=123)).status_code == 422
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json() == {"ready": True}
    assert client.get("/model").json()["challenger"]["mode"] == "shadow"
    metrics = client.get("/metrics").text
    assert "fdm_score_seconds" in metrics and "fdm_decisions_total" in metrics
    assert client.post("/admin/reload").status_code == 401


def test_not_ready_without_champion(tmp_path):
    settings = Settings(env="test", registry_backend="local", work_dir=tmp_path / "empty", shadow_enabled=False)
    with TestClient(create_app(settings)) as c:
        assert c.get("/readyz").status_code == 503
        assert c.post("/score", json=body()).status_code == 503
        assert c.get("/healthz").status_code == 200
