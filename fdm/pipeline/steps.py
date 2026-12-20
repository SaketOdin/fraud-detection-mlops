"""Pipeline steps as plain functions: generate | features | train | evaluate | register | promote | monitor.

Each step reads and writes files under the workspace (``FDM_WORK_DIR``) and talks to the
registry/tracker through ports, so the CLI, the demo, CI and an orchestrator (Prefect, Airflow,
a CronJob) can all call the same functions.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fdm.config import Settings
from fdm.data import generator as gen
from fdm.features.definitions import FEATURE_NAMES, FEATURE_VERSION
from fdm.features.offline import compute_features
from fdm.features.store import OfflineFeatureStore
from fdm.monitoring.drift import DriftReport, monitor
from fdm.registry.base import CHALLENGER, CHAMPION, PREVIOUS, ModelRegistry, NullTracker, Tracker
from fdm.registry.gate import GateDecision, GateRules, decide
from fdm.registry.local import LocalRegistry
from fdm.registry.model_card import render_model_card
from fdm.training.costs import CostConfig
from fdm.training.metrics import evaluate_scores, holdout_id
from fdm.training.models import ModelBundle, ModelKind
from fdm.training.split import Frame, build_frame, mature_window
from fdm.training.train import TrainConfig, train_on_frame


@dataclass(frozen=True)
class Workspace:
    root: Path

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def features(self) -> Path:
        return self.root / "features"

    @property
    def models(self) -> Path:
        return self.root / "models"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def registry(self) -> Path:
        return self.root / "registry"

    @property
    def artifacts(self) -> Path:
        return self.root / "mlartifacts"


def cost_config(s: Settings) -> CostConfig:
    return CostConfig(chargeback_fee=s.chargeback_fee, review_cost=s.review_cost,
                      false_decline_cost=s.false_decline_cost, alerts_per_day=s.alerts_per_day,
                      decline_precision=s.decline_precision)


def gate_rules(s: Settings) -> GateRules:
    return GateRules(min_pr_auc_gain=s.gate_min_pr_auc_gain, min_cost_reduction_pct=s.gate_min_cost_reduction_pct,
                     floor_pr_auc=s.gate_floor_pr_auc, alerts_per_day=s.alerts_per_day)


def make_registry(s: Settings) -> ModelRegistry:
    if s.registry_backend == "local":
        return LocalRegistry(Workspace(s.work_dir).registry, s.registered_model_name)
    from fdm.registry.mlflow_backend import MlflowRegistry

    return MlflowRegistry(s.tracking_uri(), s.registered_model_name)


def make_tracker(s: Settings) -> Tracker:
    if s.registry_backend == "local":
        return NullTracker()
    from fdm.registry.mlflow_backend import MlflowTracker

    uri = s.tracking_uri()
    # Local backends keep artifacts in the workspace; a tracking server decides its own artifact store.
    local = uri.startswith(("sqlite:", "file:"))
    return MlflowTracker(uri, s.mlflow_experiment, artifact_root=Workspace(s.work_dir).artifacts if local else None)


def _ts(x: str | pd.Timestamp | None) -> pd.Timestamp | None:
    return None if x is None or x == "" else pd.Timestamp(x)


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=str))


# --------------------------------------------------------------------- generate
def step_generate(s: Settings, cfg: gen.GeneratorConfig) -> dict[str, Any]:
    ws = Workspace(s.work_dir)
    t0 = time.perf_counter()
    data = gen.generate(cfg)
    data.save(ws.data)
    return {**gen.summarize(data.transactions), "seconds": round(time.perf_counter() - t0, 2),
            "path": str(ws.data), "synthetic": True, "seed": cfg.seed}


def load_data(s: Settings) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    ws = Workspace(s.work_dir)
    if not (ws.data / "transactions.parquet").exists():
        raise FileNotFoundError(f"no data in {ws.data}: run `fdm generate` first")
    txns, labels = gen.load(ws.data)
    meta_path = ws.data / "generator.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return txns, labels, meta


# --------------------------------------------------------------------- features
def step_features(s: Settings) -> dict[str, Any]:
    ws = Workspace(s.work_dir)
    txns, labels, _ = load_data(s)
    t0 = time.perf_counter()
    feats = compute_features(txns, labels)
    path = OfflineFeatureStore(ws.features).write(feats)
    return {"rows": len(feats), "features": len(FEATURE_NAMES), "feature_version": FEATURE_VERSION,
            "seconds": round(time.perf_counter() - t0, 2), "path": str(path)}


# ------------------------------------------------------------------------ train
def step_train(s: Settings, as_of: str | None = None, window_start: str | None = None, n_trials: int = 10,
               kinds: tuple[ModelKind, ...] = ("logreg", "lgbm"), name_prefix: str = "fdm") -> dict[str, Any]:
    ws = Workspace(s.work_dir)
    txns, _, meta = load_data(s)
    store = OfflineFeatureStore(ws.features)
    feats = store.read()
    as_of_ts = _ts(as_of) or pd.Timestamp(txns["ts"].max())
    start_ts = _ts(window_start)
    frame = mature_window(feats, txns, FEATURE_NAMES, start_ts, as_of_ts, s.label_maturity_days)
    cfg = TrainConfig(kinds=kinds, n_trials=n_trials, seed=s.seed, cost=cost_config(s))
    window = {"as_of": str(as_of_ts), "window_start": str(start_ts) if start_ts is not None else str(frame.start()),
              "label_maturity_days": str(s.label_maturity_days)}
    result = train_on_frame(frame, FEATURE_NAMES, FEATURE_VERSION, cfg, name_prefix=name_prefix,
                            data_meta={"generator": meta.get("generator", {}), "synthetic": True}, window=window)
    tracker = make_tracker(s)
    out: dict[str, Any] = {"selected": result.best.model_id, "models": {}, "split": result.split,
                           "timings": result.timings, "as_of": str(as_of_ts)}
    for kind, bundle in result.bundles.items():
        path = bundle.save(ws.models / bundle.model_id / "bundle.joblib")
        run_id = tracker.log_training(bundle, path, extra={"selected": kind == result.selected})
        _write_json(ws.models / bundle.model_id / "metrics.json", {**bundle.summary(), "run_id": run_id})
        out["models"][kind] = {"model_id": bundle.model_id, "run_id": run_id, "path": str(path),
                               "thresholds": bundle.thresholds.to_dict(),
                               "valid": _pick(bundle.metrics["valid"]), "test": _pick(bundle.metrics["test"])}
    _write_json(ws.models / "latest.json", {"model_id": result.best.model_id,
                                            "run_id": out["models"][result.selected]["run_id"]})
    return out


_KEY_METRICS = ("pr_auc", "roc_auc", "recall_at_p80", "expected_cost", "cost_per_1k_txn", "savings_pct",
                "alerts_per_day", "recall_at_threshold", "brier", "ece", "n", "n_fraud")


def _pick(m: dict[str, float]) -> dict[str, float]:
    return {k: round(float(m[k]), 5) for k in _KEY_METRICS if k in m}


def resolve_model(s: Settings, ref: str = "latest") -> tuple[ModelBundle, Path | None, str | None]:
    """``latest`` | ``alias:<name>`` | ``version:<n>`` | a model id under the workspace."""
    ws = Workspace(s.work_dir)
    if ref.startswith(("alias:", "version:")):
        reg = make_registry(s)
        kind, val = ref.split(":", 1)
        mv = reg.get_by_alias(val) if kind == "alias" else reg.get_version(val)
        if mv is None:
            raise LookupError(f"registry has no model with {ref}")
        return reg.load_bundle(mv), None, mv.run_id
    if ref == "latest":
        latest = json.loads((ws.models / "latest.json").read_text())
        ref, run_id = latest["model_id"], latest.get("run_id")
    else:
        mfile = ws.models / ref / "metrics.json"
        run_id = json.loads(mfile.read_text()).get("run_id") if mfile.exists() else None
    path = ws.models / ref / "bundle.joblib"
    return ModelBundle.load(path), path, run_id


# --------------------------------------------------------------------- evaluate
def holdout_frame(s: Settings, bundle: ModelBundle) -> Frame:
    """The bundle's own test window, rebuilt from the offline store with labels as of its ``as_of``."""
    ws = Workspace(s.work_dir)
    txns, _, _ = load_data(s)
    start, end = pd.Timestamp(bundle.window["test_start"]), pd.Timestamp(bundle.window["test_end"])
    feats = OfflineFeatureStore(ws.features).read(start, end + pd.Timedelta(microseconds=1))
    as_of = pd.Timestamp(bundle.window["as_of"])
    labels = pd.DataFrame({"txn_id": txns["txn_id"], "y": gen.labels_as_of(txns, as_of)})
    return build_frame(feats, labels, bundle.feature_names)


def window_frame(s: Settings, start: str | None, end: str | None, as_of: str | None,
                 feature_names: list[str] | None = None) -> tuple[Frame, pd.Timestamp]:
    ws = Workspace(s.work_dir)
    txns, _, _ = load_data(s)
    as_of_ts = _ts(as_of) or pd.Timestamp(txns["ts"].max())
    feats = OfflineFeatureStore(ws.features).read(_ts(start), _ts(end))
    labels = pd.DataFrame({"txn_id": txns["txn_id"], "y": gen.labels_as_of(txns, as_of_ts)})
    return build_frame(feats, labels, feature_names or FEATURE_NAMES), as_of_ts


def evaluate_bundle(bundle: ModelBundle, frame: Frame) -> dict[str, float]:
    if bundle.feature_version != FEATURE_VERSION:
        raise ValueError(f"model was trained on features {bundle.feature_version}, store serves {FEATURE_VERSION}")
    p = bundle.predict_proba(frame.X)
    return evaluate_scores(frame.y, p, frame.amount, bundle.thresholds, bundle.cost, frame.days())


def step_evaluate(s: Settings, model: str = "latest", split: str = "test", start: str | None = None,
                  end: str | None = None, as_of: str | None = None) -> dict[str, Any]:
    bundle, _, _ = resolve_model(s, model)
    if split == "test":
        frame = holdout_frame(s, bundle)
    else:
        frame, _ = window_frame(s, start, end, as_of, bundle.feature_names)
    metrics = evaluate_bundle(bundle, frame)
    return {"model_id": bundle.model_id, "split": split, "holdout_id": holdout_id(frame.ids, frame.y),
            "window": {"start": frame.start(), "end": frame.end()}, "metrics": metrics}


# --------------------------------------------------------------------- register
def step_register(s: Settings, model: str = "latest") -> dict[str, Any]:
    ws = Workspace(s.work_dir)
    bundle, path, run_id = resolve_model(s, model)
    if path is None:
        raise ValueError("register takes a trained model from the workspace, not a registry reference")
    reg = make_registry(s)
    mv = reg.register(bundle, path, run_id)
    card = render_model_card(bundle, reg.name, mv.version)
    reg.attach_model_card(mv.version, card)
    card_path = ws.reports / "model_cards" / f"{reg.name}-v{mv.version}.md"
    card_path.parent.mkdir(parents=True, exist_ok=True)
    card_path.write_text(card, encoding="utf-8")
    reg.set_alias(CHALLENGER, mv.version)
    return {"name": reg.name, "version": mv.version, "model_id": bundle.model_id, "alias": CHALLENGER,
            "model_card": str(card_path), "run_id": run_id}


# ---------------------------------------------------------------------- promote
def step_promote(s: Settings, dry_run: bool = False) -> dict[str, Any]:
    ws = Workspace(s.work_dir)
    reg = make_registry(s)
    ch_mv = reg.get_by_alias(CHALLENGER)
    if ch_mv is None:
        raise LookupError("no challenger registered: run `fdm register` first")
    challenger = reg.load_bundle(ch_mv)
    frame = holdout_frame(s, challenger)
    hid = holdout_id(frame.ids, frame.y)
    ch_metrics = evaluate_bundle(challenger, frame)

    champ_mv = reg.get_by_alias(CHAMPION)
    champ_metrics: dict[str, float] | None = None
    if champ_mv is not None:
        champion = reg.load_bundle(champ_mv)
        champ_metrics = evaluate_bundle(champion, frame)  # same rows, same labels
    decision: GateDecision = decide(ch_metrics, hid, champ_metrics, hid if champ_metrics else None, gate_rules(s))

    if decision.promote and not dry_run:
        if champ_mv is not None:
            reg.set_alias(PREVIOUS, champ_mv.version)
        reg.set_alias(CHAMPION, ch_mv.version)
        reg.delete_alias(CHALLENGER)
    if not dry_run:
        reg.set_tag(ch_mv.version, "gate", "promoted" if decision.promote else "rejected")
        reg.set_tag(ch_mv.version, "gate_holdout_id", hid)
        card = render_model_card(challenger, reg.name, ch_mv.version, gate=decision.to_dict())
        reg.attach_model_card(ch_mv.version, card)
        (ws.reports / "model_cards").mkdir(parents=True, exist_ok=True)
        (ws.reports / "model_cards" / f"{reg.name}-v{ch_mv.version}.md").write_text(card, encoding="utf-8")
    out = {"challenger_version": ch_mv.version, "champion_version": champ_mv.version if champ_mv else None,
           "promoted": decision.promote, "dry_run": dry_run, "holdout": {"id": hid, "start": frame.start(),
                                                                       "end": frame.end(), "n": len(frame),
                                                                       "n_fraud": int(frame.y.sum())},
           "challenger": _pick(ch_metrics), "champion": _pick(champ_metrics) if champ_metrics else None,
           "checks": decision.checks, "reasons": decision.reasons}
    _write_json(ws.reports / f"promotion_v{ch_mv.version}.json", out)
    return out


# ---------------------------------------------------------------------- monitor
def step_monitor(s: Settings, start: str | None, end: str | None = None, as_of: str | None = None,
                 model: str = f"alias:{CHAMPION}", name: str | None = None) -> tuple[DriftReport, dict[str, str]]:
    ws = Workspace(s.work_dir)
    bundle, _, _ = resolve_model(s, model)
    frame, as_of_ts = window_frame(s, start, end, as_of, bundle.feature_names)
    cutoff = np.datetime64(as_of_ts - pd.Timedelta(days=s.label_maturity_days), "us")
    report = monitor(bundle, frame, frame.ts < cutoff, str(as_of_ts))
    stem = name or f"drift_{bundle.model_id}"
    ws.reports.mkdir(parents=True, exist_ok=True)
    paths = {"markdown": str(ws.reports / f"{stem}.md"), "html": str(ws.reports / f"{stem}.html"),
             "json": str(ws.reports / f"{stem}.json")}
    Path(paths["markdown"]).write_text(report.to_markdown(), encoding="utf-8")
    Path(paths["html"]).write_text(report.to_html(), encoding="utf-8")
    _write_json(Path(paths["json"]), report.to_dict())
    return report, paths


# ------------------------------------------------------------------ batch score
def step_score_batch(s: Settings, input_path: Path, output_path: Path, model: str = f"alias:{CHAMPION}",
                     labels_path: Path | None = None) -> dict[str, Any]:
    """Score a parquet/CSV of transactions offline. Features are computed over the file itself, so
    include enough history (7 days) before the rows you care about."""
    bundle, _, _ = resolve_model(s, model)
    txns = pd.read_csv(input_path, parse_dates=["ts"]) if input_path.suffix == ".csv" else pd.read_parquet(input_path)
    labels = pd.read_parquet(labels_path) if labels_path else None
    feats = compute_features(txns, labels)
    X = feats[bundle.feature_names].to_numpy(dtype=float)
    p = bundle.predict_proba(X)
    decision = bundle.decide(p, feats["amount"].to_numpy(float))
    out = pd.DataFrame({"txn_id": feats["txn_id"], "ts": feats["ts"], "score": p, "decision": decision})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix == ".csv":
        out.to_csv(output_path, index=False)
    else:
        out.to_parquet(output_path, index=False)
    counts = out["decision"].value_counts().to_dict()
    return {"model_id": bundle.model_id, "rows": len(out), "decisions": {str(k): int(v) for k, v in counts.items()},
            "output": str(output_path)}
