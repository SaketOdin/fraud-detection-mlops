"""End-to-end lifecycle demo (synthetic data):

1. generate 6 months of transactions with concept drift switched on from day 120;
2. build the offline feature store;
3. train v1 on the pre-drift period, register it, promote it (no champion yet -> absolute checks);
4. monitor the drift period with v1 -> data drift, prediction drift, performance decay;
5. retrain v2 on a recent window that includes drifted data, register it as challenger;
6. run the champion/challenger gate on v2's holdout -> promote (or not, if v2 does not beat v1);
7. write ``reports/demo_summary.json`` and ``reports/DEMO_RESULTS.md``.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import pandas as pd

from fdm.config import Settings
from fdm.data.generator import GeneratorConfig
from fdm.pipeline import steps

MARKER = ".fdm-workspace"


def _prepare(root: Path) -> None:
    if root.exists() and any(root.iterdir()):
        if not (root / MARKER).exists():
            raise FileExistsError(f"{root} is not empty and was not created by fdm; pick another --work-dir")
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    (root / MARKER).write_text("created by fdm demo\n")


def run_demo(s: Settings, quick: bool = False, seed: int = 42, n_trials: int | None = None,
             log: Any = print) -> dict[str, Any]:
    _prepare(s.work_dir)
    t_start = time.perf_counter()
    trials = n_trials if n_trials is not None else (3 if quick else 10)
    cfg = GeneratorConfig(seed=seed, n_customers=600 if quick else 2000, n_days=182, drift_start_day=120)
    start = pd.Timestamp(cfg.start)
    drift_day = start + pd.Timedelta(days=cfg.drift_start_day or 0)
    end = start + pd.Timedelta(days=cfg.n_days)
    summary: dict[str, Any] = {"seed": seed, "quick": quick, "synthetic": True, "n_trials": trials,
                               "drift_start": str(drift_day)}

    log("[1/7] generating synthetic transactions (drift from day 120)")
    summary["data"] = steps.step_generate(s, cfg)
    log(f"      {summary['data']['n_transactions']:,} txns, fraud rate {summary['data']['fraud_rate']:.3%}")

    log("[2/7] building point-in-time features (offline store)")
    summary["features"] = steps.step_features(s)

    log("[3/7] training v1 on the pre-drift period")
    v1 = steps.step_train(s, as_of=str(drift_day), n_trials=trials, name_prefix="v1")
    summary["train_v1"] = v1
    reg_v1 = steps.step_register(s)
    prom_v1 = steps.step_promote(s)
    summary["register_v1"], summary["promote_v1"] = reg_v1, prom_v1
    log(f"      selected {v1['selected']}; registry v{reg_v1['version']} promoted={prom_v1['promoted']}")

    log("[4/7] monitoring the drift period with the champion (v1)")
    report, paths = steps.step_monitor(s, start=str(drift_day), end=None, as_of=str(end), name="drift_v1_after")
    report_pre, _ = steps.step_monitor(
        s, start=str(drift_day - pd.Timedelta(days=21)), end=str(drift_day),
        as_of=str(drift_day + pd.Timedelta(days=21)),
        name="drift_v1_before")
    summary["monitor_before_drift"] = {"score_psi": report_pre.score_psi, "alerts": report_pre.alerts,
                                       "retrain_recommended": report_pre.retrain_recommended,
                                       "top_psi": dict(list(report_pre.feature_psi.items())[:5])}
    summary["monitor_after_drift"] = {"score_psi": report.score_psi, "alerts": report.alerts,
                                      "retrain_recommended": report.retrain_recommended,
                                      "top_psi": dict(list(report.feature_psi.items())[:5]),
                                      "performance": report.performance, "reference": report.reference_performance,
                                      "report": paths}
    log(f"      retrain_recommended={report.retrain_recommended}; {len(report.alerts)} alert(s)")

    log("[5/7] retraining v2 on a recent window (includes drifted data)")
    v2 = steps.step_train(s, as_of=str(end), window_start=str(start + pd.Timedelta(days=75)), n_trials=trials,
                          name_prefix="v2")
    summary["train_v2"] = v2
    reg_v2 = steps.step_register(s)
    summary["register_v2"] = reg_v2

    log("[6/7] champion/challenger gate on v2's holdout")
    prom_v2 = steps.step_promote(s)
    summary["promote_v2"] = prom_v2
    log(f"      promoted={prom_v2['promoted']}: " + "; ".join(prom_v2["reasons"]))

    summary["seconds"] = round(time.perf_counter() - t_start, 1)
    ws = steps.Workspace(s.work_dir)
    (ws.reports / "demo_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (ws.reports / "DEMO_RESULTS.md").write_text(render_summary(summary), encoding="utf-8")
    log(f"[7/7] done in {summary['seconds']}s -> {ws.reports / 'DEMO_RESULTS.md'}")
    return summary


def _row(name: str, m: dict[str, float]) -> str:
    return (f"| {name} | {m['pr_auc']:.3f} | {m['recall_at_p80']:.3f} | {m['cost_per_1k_txn']:.1f} | "
            f"{m['savings_pct']:.1f}% | {m['alerts_per_day']:.1f} | {int(m['n']):,} / {int(m['n_fraud'])} |")


def render_summary(s: dict[str, Any]) -> str:
    d = s["data"]
    hdr = ("| Model | PR-AUC | Recall@P0.8 | Cost / 1k txn ($) | Savings vs no model | Alerts/day | Rows / frauds |\n"
           "|---|---|---|---|---|---|---|")
    v1, v2 = s["train_v1"], s["train_v2"]
    lines = [
        f"# Lifecycle demo results (synthetic data, seed {s['seed']})",
        "",
        "Generated by `fdm demo`. Synthetic data: these numbers say the pipeline works end to end; they say",
        "nothing about performance on real card fraud.",
        "",
        f"- Data: {d['n_transactions']:,} transactions, {d['n_fraud']:,} fraud ({d['fraud_rate']:.2%}), "
        f"drift from {s['drift_start'][:10]}; fraud by type: {d['fraud_by_type']}",
        f"- Optuna trials per boosting model: {s['n_trials']}; total runtime {s['seconds']}s",
        "",
        "## v1 (trained before drift): own test window",
        "",
        hdr,
        *[_row(k, m["test"]) for k, m in v1["models"].items()],
        "",
        f"Selected on validation cost: `{v1['selected']}`.",
        "",
        "## Monitoring v1",
        "",
        f"- Before drift (last 3 weeks before the drift, labels matured): score PSI "
        f"{s['monitor_before_drift']['score_psi']:.3f}, retrain recommended: "
        f"{s['monitor_before_drift']['retrain_recommended']}",
        *[f"  - {a}" for a in s["monitor_before_drift"]["alerts"]],
        f"- After drift (two months, labels as of the end of data): score PSI "
        f"{s['monitor_after_drift']['score_psi']:.3f}, "
        f"retrain recommended: {s['monitor_after_drift']['retrain_recommended']}",
        *[f"  - {a}" for a in s["monitor_after_drift"]["alerts"]],
        "",
        "## v2 (retrained on a window including drift): own test window",
        "",
        hdr,
        *[_row(k, m["test"]) for k, m in v2["models"].items()],
        "",
        "## Champion/challenger gate (same holdout: v2's test window)",
        "",
        hdr,
    ]
    p2 = s["promote_v2"]
    if p2.get("champion"):
        lines.append(_row(f"champion v{p2['champion_version']}", p2["champion"]))
    lines.append(_row(f"challenger v{p2['challenger_version']}", p2["challenger"]))
    lines += ["", f"**Promoted: {p2['promoted']}** (holdout `{p2['holdout']['id']}`)", "",
              *[f"- {r}" for r in p2["reasons"]], ""]
    return "\n".join(lines)
