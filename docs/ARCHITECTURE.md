# Architecture

`fraud-detection-mlops` is a classic-ML system for card-fraud scoring with the production plumbing
around the model: point-in-time features, an offline/online feature store, time-based training with
calibration and cost-based thresholds, an MLflow registry with a champion/challenger gate, a FastAPI
scoring service with shadow mode, drift monitoring and a retraining loop. All data is synthetic.

## 1. Components

```mermaid
flowchart LR
  subgraph Data
    G[Synthetic generator<br/>fdm.data.generator] --> T[(transactions.parquet)]
    G --> L[(label events<br/>chargebacks, delayed)]
    P[Public CSV adapter<br/>bring your own file] -.-> TR
  end
  subgraph Features
    D[definitions.py<br/>windows, formulas, version]
    T --> OFF[offline.py<br/>vectorised, point-in-time]
    L --> OFF
    OFF --> FS[(offline store<br/>parquet + DuckDB)]
    D --- OFF
    D --- ON[online.py<br/>per-entity state]
  end
  subgraph Training
    FS --> TR[train: time split<br/>LR + LightGBM + Optuna]
    TR --> CAL[Platt calibration<br/>cost-based thresholds]
    CAL --> B[ModelBundle<br/>model, thresholds, SHAP, drift reference]
  end
  subgraph Registry["Tracking + registry (MLflow)"]
    B --> RUN[run: params, metrics, artifacts]
    RUN --> MV[model versions<br/>aliases: champion / challenger / previous]
    MV --> GATE{promotion gate<br/>same holdout}
    GATE --> MV
    MV --> CARD[model card per version]
  end
  subgraph Serving
    MV --> API[FastAPI /score]
    ON --> API
    API --> SH[shadow challenger<br/>logged, not acted on]
    API --> LLM[/explain: case note<br/>fake or Claude/]
    API --> PROM[(Prometheus metrics)]
  end
  subgraph Monitoring
    FS --> MON[PSI per feature, score PSI,<br/>decay on matured labels]
    MV --> MON
    MON -->|retrain recommended| TR
  end
```

## 2. Code layout (ports and adapters where it pays)

| Package | Responsibility | Ports / adapters |
|---|---|---|
| `fdm.data` | synthetic generator, label-delay helpers, public CSV adapter | - |
| `fdm.features` | feature definitions, offline + online implementations, offline store | `OnlineFeatureStore` -> `InMemoryOnlineStore` (Redis would slot in here) |
| `fdm.training` | splits, models, calibration, Optuna, costs, metrics, orchestration | - |
| `fdm.registry` | tracking, registry, gate, model cards | `Tracker`, `ModelRegistry` -> MLflow, local directory |
| `fdm.serving` | FastAPI app, scorer, shadow log | depends only on ports |
| `fdm.monitoring` | PSI, drift report (markdown/HTML/JSON) | - |
| `fdm.llm` | analyst case notes | `CaseNoteWriter` -> fake (default), Claude |
| `fdm.pipeline` | CLI steps and the lifecycle demo | - |

Configuration is `pydantic-settings` with the `FDM_` prefix (`fdm/config.py`, `.env.example`);
logs are structlog (JSON in prod, to stderr so CLI stdout stays JSON); metrics are Prometheus.

## 3. Data and time

* Every transaction has a unique microsecond timestamp. Fraud rows also carry `label_ts`, when the
  chargeback arrives (1 day + Exp(6 days)). Some disputes are "friendly fraud" on genuine purchases:
  unlearnable label noise that caps precision, as in real data.
* `as_of` is the moment training happens. Labels used are those with `label_ts <= as_of`; rows newer
  than `as_of - label_maturity_days` (21 by default) are excluded from training and holdouts.
* Splits are by time: train (70%), valid (15%), test (15%) of the mature window. The last 15% of
  train is the boosting early-stopping set; valid drives Optuna, calibration, thresholds and model
  choice; test is only reported and becomes the drift reference.

## 4. Lifecycle

```mermaid
sequenceDiagram
  participant Gen as generate
  participant FS as features
  participant Tr as train
  participant Reg as registry
  participant Gate as promote
  participant Mon as monitor
  Gen->>FS: transactions + label events
  FS->>Tr: offline store (point-in-time)
  Tr->>Reg: v1 bundle + MLflow run
  Reg->>Gate: v1 = challenger
  Gate->>Reg: no champion -> absolute checks -> v1 champion
  Note over Gen: concept drift from day 120
  Mon->>Reg: champion v1 on the drift period
  Mon-->>Tr: PSI / decay alerts -> retrain recommended
  Tr->>Reg: v2 (recent window) = challenger, shadow in serving
  Gate->>Reg: v1 vs v2 on v2's holdout -> promote if cheaper AND higher PR-AUC
```

Each arrow is a CLI step (`fdm generate | features | train | evaluate | register | promote |
monitor`), a plain Python function in `fdm/pipeline/steps.py`. `fdm demo` chains them;
`scripts/lifecycle.sh` shows the same as shell steps, the form a CronJob or Prefect flow would call.

## 5. Serving path

`POST /score`: validate (pydantic) -> under a lock, read online features then ingest the transaction
-> champion `predict_proba` (calibrated) -> decision from frozen thresholds -> top-3 positive SHAP
contributions with plain-English descriptions -> response with latency. The challenger, if present
and shadow mode is on, scores the same feature vector in a FastAPI background task; the outcome goes
to a JSONL shadow log, `/shadow/summary` and Prometheus counters, never to the caller.
`POST /labels` feeds chargebacks into merchant risk. `POST /explain` is read-only and adds a case note.

Metrics: `fdm_score_seconds`, `fdm_online_features_seconds`, `fdm_model_seconds`,
`fdm_decisions_total{decision,model_version}`, `fdm_score` (distribution), `fdm_shadow_*`,
`fdm_labels_ingested_total`, `fdm_model_loaded{role,version}`.

## 6. Explanations

SHAP values in log-odds space: LightGBM's native TreeSHAP (`pred_contrib=True`, the algorithm behind
`shap.TreeExplainer`, cross-checked in tests when `shap` is installed) and exact linear SHAP for
logistic regression. Contributions are additive (`sum + base = raw score`, tested). Global importance
(mean |SHAP| on test) goes into the model card and drives which features drift alerts watch.

## 7. LLM touch (optional)

`/explain` turns SHAP reasons into a two-to-four-sentence analyst note. Default writer is a
deterministic template. With `FDM_LLM_PROVIDER=claude` it calls `claude-opus-5-5` through
`client.beta.messages.create` with adaptive thinking, `output_config.effort="low"`, the
`server-side-fallback-2026-07-01` beta with `fallbacks="default"`, a prompt-cached system prompt, no
sampling parameters, no prefill, no forced tool choice; `stop_reason` is checked and any refusal or
error falls back to the template. The LLM never changes the score or the decision. Tests use a fake
client and never call the API.

## 8. Deployment

* `Dockerfile`: multi-stage, non-root (uid 10001), `libgomp1` for LightGBM, healthcheck.
* `docker-compose.yml`: Postgres, MLflow server (Postgres backend, served artifacts), a `trainer`
  job that runs the demo against the server, the API and Prometheus.
* `deploy/k8s/fraud-api.yaml`: namespace, ConfigMap, Deployment (probes, read-only root FS, dropped
  capabilities), Service, HPA (CPU 65%, 2-10 replicas), PDB. Scaling beyond one replica needs a
  shared online store (see ADR 0004).
* `.devcontainer/`: Python 3.12 + Postgres for MLflow; CI builds it and runs the tests inside.

## 9. Known gaps

* No shared online store (Redis) adapter; per-replica state only.
* No authentication on `/score` (expected behind a gateway); `/admin/reload` takes a token.
* The cost model assumes perfect analysts and zero cost for declined fraud.
* Drift thresholds are conventions, not tuned on real alert outcomes.
* Everything is validated on synthetic data only.
