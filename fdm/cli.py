"""``fdm`` command line: generate | features | train | evaluate | register | promote | monitor |
score-batch | train-public | serve | demo.

Every command prints JSON on stdout (logs go to stderr) so steps compose in shell scripts and CI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from fdm.config import Settings


def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _settings(args: argparse.Namespace) -> Settings:
    overrides: dict[str, Any] = {}
    if getattr(args, "work_dir", None):
        overrides["work_dir"] = Path(args.work_dir)
    if getattr(args, "registry", None):
        overrides["registry_backend"] = args.registry
    return Settings(**overrides)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fdm", description="Fraud detection MLOps pipeline (synthetic data).")
    p.add_argument("--work-dir", help="workspace directory (default: FDM_WORK_DIR or .fdm)")
    p.add_argument("--registry", choices=["mlflow", "local"], help="registry backend (default: FDM_REGISTRY_BACKEND)")
    sub = p.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="generate synthetic transactions")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--customers", type=int, default=2000)
    g.add_argument("--merchants", type=int, default=400)
    g.add_argument("--days", type=int, default=182)
    g.add_argument("--start", default="2026-01-01")
    g.add_argument("--drift-start-day", type=int, default=None, help="switch concept drift on from this day")

    sub.add_parser("features", help="compute point-in-time features into the offline store")

    t = sub.add_parser("train", help="train logistic regression + LightGBM on a mature window")
    t.add_argument("--as-of", help="training time; labels as known then (default: end of data)")
    t.add_argument("--window-start", help="ignore rows before this timestamp")
    t.add_argument("--trials", type=int, default=10, help="Optuna trials for LightGBM")
    t.add_argument("--models", default="logreg,lgbm")
    t.add_argument("--prefix", default="fdm")

    e = sub.add_parser("evaluate", help="evaluate a model; optional quality gate (exit 1 on failure)")
    e.add_argument("--model", default="latest", help="latest | alias:<a> | version:<n> | <model_id>")
    e.add_argument("--split", choices=["test", "window"], default="test")
    e.add_argument("--start")
    e.add_argument("--end")
    e.add_argument("--as-of")
    e.add_argument("--min-pr-auc", type=float)
    e.add_argument("--max-cost-per-1k", type=float)
    e.add_argument("--min-savings-pct", type=float)

    r = sub.add_parser("register", help="register a trained model as the challenger (+ model card)")
    r.add_argument("--model", default="latest")

    pr = sub.add_parser("promote", help="champion/challenger gate on the challenger's holdout")
    pr.add_argument("--dry-run", action="store_true")

    m = sub.add_parser("monitor", help="drift report (PSI, prediction drift, performance decay)")
    m.add_argument("--start", required=True)
    m.add_argument("--end")
    m.add_argument("--as-of")
    m.add_argument("--model", default="alias:champion")
    m.add_argument("--name")
    m.add_argument("--fail-on-drift", action="store_true", help="exit 3 when retraining is recommended")

    sb = sub.add_parser("score-batch", help="score a parquet/CSV file of transactions")
    sb.add_argument("--input", required=True)
    sb.add_argument("--output", required=True)
    sb.add_argument("--labels", help="optional label-events parquet for merchant risk")
    sb.add_argument("--model", default="alias:champion")

    tp = sub.add_parser("train-public", help="train on a user-supplied creditcard.csv (Time,V1..V28,Amount,Class)")
    tp.add_argument("--csv", required=True)
    tp.add_argument("--trials", type=int, default=10)

    sv = sub.add_parser("serve", help="run the scoring API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)

    d = sub.add_parser("demo", help="full lifecycle: train v1, drift, detect, retrain v2, gate")
    d.add_argument("--quick", action="store_true", help="smaller data and search budget (CI)")
    d.add_argument("--seed", type=int, default=42)
    d.add_argument("--trials", type=int)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from fdm.observability import configure_logging

    s = _settings(args)
    configure_logging(s.env)
    from fdm.pipeline import steps

    if args.cmd == "generate":
        from fdm.data.generator import GeneratorConfig

        cfg = GeneratorConfig(seed=args.seed, n_customers=args.customers, n_merchants=args.merchants,
                              n_days=args.days, start=args.start, drift_start_day=args.drift_start_day)
        _print(steps.step_generate(s, cfg))
    elif args.cmd == "features":
        _print(steps.step_features(s))
    elif args.cmd == "train":
        kinds = tuple(k.strip() for k in args.models.split(",") if k.strip())
        _print(steps.step_train(s, as_of=args.as_of, window_start=args.window_start, n_trials=args.trials,
                                kinds=kinds, name_prefix=args.prefix))
    elif args.cmd == "evaluate":
        res = steps.step_evaluate(s, model=args.model, split=args.split, start=args.start, end=args.end,
                                  as_of=args.as_of)
        m = res["metrics"]
        failures = []
        if args.min_pr_auc is not None and m["pr_auc"] < args.min_pr_auc:
            failures.append(f"PR-AUC {m['pr_auc']:.4f} < {args.min_pr_auc}")
        if args.max_cost_per_1k is not None and m["cost_per_1k_txn"] > args.max_cost_per_1k:
            failures.append(f"cost/1k {m['cost_per_1k_txn']:.2f} > {args.max_cost_per_1k}")
        if args.min_savings_pct is not None and m["savings_pct"] < args.min_savings_pct:
            failures.append(f"savings {m['savings_pct']:.1f}% < {args.min_savings_pct}%")
        res["gate"] = {"passed": not failures, "failures": failures}
        _print(res)
        if failures:
            print("QUALITY GATE FAILED: " + "; ".join(failures), file=sys.stderr)
            return 1
    elif args.cmd == "register":
        _print(steps.step_register(s, model=args.model))
    elif args.cmd == "promote":
        _print(steps.step_promote(s, dry_run=args.dry_run))
    elif args.cmd == "monitor":
        report, paths = steps.step_monitor(s, start=args.start, end=args.end, as_of=args.as_of, model=args.model,
                                           name=args.name)
        _print({"retrain_recommended": report.retrain_recommended, "alerts": report.alerts,
                "score_psi": report.score_psi, "top_feature_psi": dict(list(report.feature_psi.items())[:10]),
                "performance": report.performance, "reports": paths})
        if args.fail_on_drift and report.retrain_recommended:
            return 3
    elif args.cmd == "score-batch":
        _print(steps.step_score_batch(s, Path(args.input), Path(args.output), model=args.model,
                                      labels_path=Path(args.labels) if args.labels else None))
    elif args.cmd == "train-public":
        from fdm.data.public_adapter import train_public

        _print(train_public(s, Path(args.csv), n_trials=args.trials))
    elif args.cmd == "serve":
        import uvicorn

        uvicorn.run("fdm.serving.api:create_app", factory=True, host=args.host, port=args.port)
    elif args.cmd == "demo":
        from fdm.pipeline.demo import run_demo

        summary = run_demo(s, quick=args.quick, seed=args.seed, n_trials=args.trials,
                           log=lambda m: print(m, file=sys.stderr, flush=True))
        _print({"promoted_v2": summary["promote_v2"]["promoted"],
                "retrain_recommended": summary["monitor_after_drift"]["retrain_recommended"],
                "results": str(steps.Workspace(s.work_dir).reports / "DEMO_RESULTS.md"),
                "seconds": summary["seconds"]})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
