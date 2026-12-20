"""The CLI steps end to end on a tiny dataset with the local registry (MLflow is covered in
test_registry and by `fdm demo` in CI)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from fdm.cli import main

pytestmark = pytest.mark.slow


def run(capsys, *args: str) -> dict:
    code = main(list(args))
    out = capsys.readouterr().out
    assert code == 0, out
    return json.loads(out)


def test_generate_to_promote_to_monitor(tmp_path, capsys, monkeypatch):
    ws = str(tmp_path / "ws")
    monkeypatch.setenv("FDM_LABEL_MATURITY_DAYS", "14")
    common = ["--work-dir", ws, "--registry", "local"]
    gen = run(capsys, *common, "generate", "--seed", "5", "--customers", "700", "--merchants", "200", "--days", "100",
              "--drift-start-day", "70")
    assert gen["synthetic"] is True and gen["n_fraud"] > 0
    assert run(capsys, *common, "features")["rows"] == gen["n_transactions"]

    v1 = run(capsys, *common, "train", "--as-of", "2026-03-12", "--trials", "1", "--prefix", "v1")
    assert v1["selected"].startswith("v1-")
    ev = run(capsys, *common, "evaluate", "--min-pr-auc", "0.05")
    assert ev["gate"]["passed"] and ev["metrics"]["pr_auc"] > 0.05
    assert main([*common, "evaluate", "--min-pr-auc", "0.9999"]) == 1  # the CI gate can fail
    capsys.readouterr()

    assert run(capsys, *common, "register")["version"] == "1"
    p1 = run(capsys, *common, "promote")
    assert p1["promoted"] is True and p1["champion"] is None

    mon = run(capsys, *common, "monitor", "--start", "2026-03-12")
    assert "retrain_recommended" in mon and mon["reports"]["html"].endswith(".html")

    run(capsys, *common, "train", "--window-start", "2026-02-01", "--trials", "1", "--prefix", "v2")
    assert run(capsys, *common, "register")["version"] == "2"
    p2 = run(capsys, *common, "promote", "--dry-run")
    assert p2["champion_version"] == "1" and set(p2["checks"]) >= {"same_holdout", "beats_cost", "beats_pr_auc"}
    assert p2["checks"]["same_holdout"] is True

    txns = pd.read_parquet(tmp_path / "ws" / "data" / "transactions.parquet").iloc[:3000]
    src = tmp_path / "batch.parquet"
    txns.drop(columns=["is_fraud", "fraud_type", "label_ts"]).to_parquet(src)
    sb = run(capsys, *common, "score-batch", "--input", str(src), "--output", str(tmp_path / "scores.csv"))
    assert sb["rows"] == 3000 and sum(sb["decisions"].values()) == 3000
    scores = pd.read_csv(tmp_path / "scores.csv")
    assert scores["score"].between(0, 1).all()
