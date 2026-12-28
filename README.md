# fraud-detection-mlops

**Classic ML in production: card-fraud scoring with the plumbing that makes it trustworthy.**

`fraud-detection-mlops` (`fdm`) covers the whole lifecycle of a tabular fraud model:
point-in-time features with label delay, an offline/online feature store with a parity test,
time-based training (logistic regression + LightGBM, Optuna, calibration), **cost-based decision
thresholds under analyst capacity**, MLflow tracking and registry with a **tested champion/challenger
gate**, a FastAPI scoring service with SHAP reasons and **shadow mode**, drift monitoring (PSI,
prediction drift, significance-tested decay) and a retraining loop, plus a CI model-quality gate.

> **All data is synthetic** (a seeded generator with planted fraud patterns and switchable drift).
> Every number below comes from a run of this code on that synthetic data, labelled with its seed.
> They show that the pipeline behaves as designed. They are **not** evidence of performance on real
> card fraud, and they will not transfer to it.

![CI](https://github.com/SaketOdin/fraud-detection-mlops/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Contents

- [The problem](#the-problem)
- [The solution](#the-solution)
- [Highlights](#highlights)
- [Architecture](#architecture)
- [High-level design](#high-level-design)
- [Low-level design](#low-level-design)
- [How the key pieces work](#how-the-key-pieces-work)
- [Design decisions](#design-decisions)
- [Quick start (no Docker, no API key)](#quick-start-no-docker-no-api-key)
- [Lifecycle demo results (synthetic data, seed 42)](#lifecycle-demo-results-synthetic-data-seed-42)
- [CI model-quality gate](#ci-model-quality-gate)
- [CLI](#cli)
- [API](#api)
- [Optional LLM touch](#optional-llm-touch)
- [Public dataset adapter](#public-dataset-adapter)
- [Configuration](#configuration)
- [Project layout](#project-layout)
- [What is and isn't verified](#what-is-and-isnt-verified)
- [Run in a dev container](#run-in-a-dev-container)
- [Built with](#built-with)
- [Glossary](#glossary)
- [License](#license)

## The problem

Training a fraud model in a notebook is the easy part. Most of the trouble comes later:

- **It looked great in tests and fails live,** because a feature used information from the future.
- **Accuracy means little.** Missing one $5,000 fraud costs more than checking ten small payments.
- **Analysts have limited time.** A model that raises 1,000 alerts a day is useless to a team of three.
- **Fraud changes.** The model gets worse, and nobody notices, because the truth arrives weeks later.
- **Replacing the model** is a risk in itself.

## The solution

The complete life of a fraud model, not only the training:

1. Features use only what was known at the moment of each payment.
2. Decision limits are chosen by **money lost**, within the number of cases analysts can check.
3. A new model must beat the current one on the same payments before it can take over.
4. It first runs in **shadow**: it scores real traffic, and nobody acts on it.
5. Monitoring compares new payments with the training data and starts retraining when they drift apart.

All payments are made up by a generator, so the numbers show that the pipeline works, not how it would do on real fraud.

## Highlights

| Area | What's implemented |
|---|---|
| **Data** | Seeded generator: customers, merchants, devices, card-present vs online, 6 months; ~1% fraud with card-testing bursts, account takeover (new device + geo jump, or hijacked session), merchant collusion rings, amount anomalies, plus friendly-fraud label noise; chargebacks arrive 1 day + Exp(6 days) later; concept + covariate drift switchable from a given day. Loader for the public `creditcard.csv` layout (bring your own file). |
| **Features** | 42 point-in-time features: count and spend per card / device / merchant over 1h / 24h / 7d, time since last, geo distance and implied speed, device novelty and age, amount vs 7-day mean, merchant risk from past labels only. A leakage test deletes the future and checks nothing changes. |
| **Feature store** | Offline: parquet queried through DuckDB. Online: in-memory per-entity state behind a port. Replay parity test: every online value equals the offline one. Feature version checked at model load. |
| **Training** | Time split with label maturity, class weights, Optuna (small budget), Platt calibration, Brier/ECE, PR-AUC, recall at fixed precision, expected cost. Native TreeSHAP / linear SHAP, global and per prediction (cross-checked against `shap`). |
| **Decisions** | Auto-decline at a precision target; review when expected loss `p x (amount + fee)` clears a bar chosen to minimise cost under an alerts/day capacity. |
| **Registry** | MLflow tracking + registry (sqlite locally, Postgres-backed server in compose), aliases `champion` / `challenger` / `previous`, a model card per version, promotion gate as a pure tested function on a shared holdout. |
| **Serving** | FastAPI `/score` (features, score, approve/review/decline, top reasons, latency), challenger in shadow, `/labels` for delayed chargebacks, `/explain` with an analyst case note, Prometheus metrics, batch scoring CLI. |
| **Monitoring** | PSI per feature with frozen bins, score PSI, recall decay on matured labels with a significance test, markdown + HTML + JSON reports, retrain recommendation. |
| **Pipeline** | `fdm generate \| features \| train \| evaluate \| register \| promote \| monitor \| score-batch` as plain functions; `fdm demo` runs the full lifecycle. |
| **Delivery** | Multi-stage non-root Dockerfile, docker-compose (API, MLflow, Postgres, Prometheus), Kubernetes (Deployment, Service, HPA, PDB), dev container, GitHub Actions (lint, types, tests, quality gate, Postgres registry test, Docker build). |

## Architecture

```mermaid
flowchart LR
  GEN[Synthetic generator<br/>seeded, drift switch] --> OFF[Offline features<br/>point-in-time]
  OFF --> FS[(Offline store<br/>parquet + DuckDB)]
  FS --> TR[Train<br/>LR + LightGBM + Optuna<br/>calibration, cost thresholds]
  TR --> ML[(MLflow<br/>runs + registry)]
  ML --> GATE{Champion / challenger gate<br/>same holdout}
  GATE --> ML
  ML --> API[FastAPI /score]
  ON[Online feature store] --> API
  API --> SH[Shadow challenger<br/>logged only]
  API --> EXP[/explain<br/>case note: fake or Claude/]
  API --> PROM[(Prometheus)]
  FS --> MON[Monitor<br/>PSI, score drift, decay]
  ML --> MON
  MON -->|retrain recommended| TR
```

Details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Decisions: [docs/adr/](docs/adr/).

## High-level design

### Main parts

| Part | What it is responsible for | Code |
|---|---|---|
| **Payment generator** | Creates payments with known fraud. | [`generate`](fdm/data/generator.py) |
| **Features** | Works out facts such as "payments in the last hour". | [`compute_features`](fdm/features/offline.py) |
| **Training** | Trains, adjusts and chooses the cheapest limits. | [`train_on_frame`](fdm/training/train.py) |
| **Model registry** | Keeps every model and marks the active one. | [`MlflowRegistry`](fdm/registry/mlflow_backend.py) |
| **Promotion gate** | Lets a new model in only if it clearly wins. | [`decide`](fdm/registry/gate.py) |
| **Scoring API** | Gives a decision and reasons. | [`create_app`](fdm/serving/api.py) |
| **Live features** | Keeps running totals for each card. | [`InMemoryOnlineStore`](fdm/features/online.py) |
| **Drift monitor** | Compares new payments with training payments. | [`monitor`](fdm/monitoring/drift.py) |
| **Cost model** | Chooses limits that lose the least money. | [`select_thresholds`](fdm/training/costs.py) |

### Layers

| Layer | Purpose | Where |
|---|---|---|
| Command line and steps | Every job, from data to monitoring | [`fdm/cli.py`](fdm/cli.py), [`fdm/pipeline`](fdm/pipeline) |
| Data | Generator and public-file reader | [`fdm/data`](fdm/data) |
| Features | One definition, two ways to compute it | [`fdm/features`](fdm/features) |
| Training | Splits, models, limits and scores | [`fdm/training`](fdm/training) |
| Model registry | Versions, gate and model card | [`fdm/registry`](fdm/registry) |
| Serving | Live scoring and analyst notes | [`fdm/serving`](fdm/serving), [`fdm/llm`](fdm/llm) |
| Monitoring | Notices change over time | [`fdm/monitoring`](fdm/monitoring) |
| Shared basics | Settings, logs and a smoke test | [`fdm/config.py`](fdm/config.py), [`fdm/observability.py`](fdm/observability.py), [`scripts`](scripts) |

## Low-level design

### Step by step: from data to a live model

1. generate() makes payments, some fraudulent. [`generate`](fdm/data/generator.py)
2. compute_features() uses only what was known before each payment. [`compute_features`](fdm/features/offline.py)
3. Recent payments whose fraud reports have not arrived are left out. [`mature_window`](fdm/training/split.py)
4. Models are trained on older data and tested on newer data. [`train_on_frame`](fdm/training/train.py)
5. Limits are chosen by total money lost, not by accuracy. [`select_thresholds`](fdm/training/costs.py)
6. The model is stored with everything it needs to run. [`step_register`](fdm/pipeline/steps.py)
7. The gate compares it with the active model on the same payments. [`decide`](fdm/registry/gate.py)

### Step by step: scoring one payment

1. A payment is posted to the score address. [`create_app.score`](fdm/serving/api.py)
2. Facts are read from running totals, before this payment is added. [`InMemoryOnlineStore.get_features`](fdm/features/online.py)
3. The active model gives a probability. [`Scorer.score`](fdm/serving/scorer.py)
4. The probability and amount become approve, review or decline. [`decide`](fdm/training/costs.py)
5. The strongest reasons are added. [`ModelBundle.reasons`](fdm/training/models.py)
6. A waiting model scores the same payment silently and is only logged. [`Scorer.shadow`](fdm/serving/scorer.py)

### Features (version `v1`)

- **Counts and amounts** per card, device and merchant over 1 hour, 24 hours and 7 days.
- **Card behaviour:** time since the last payment, distance and speed between payments, new device, amount compared with the usual.
- **Merchant risk:** past fraud rate, pulled towards 1% when a merchant has few payments.
- Amount, hour, night, online, and category.

The formulas are defined once. An offline version (for training) and an online version (running totals for live scoring) both use them, and a test proves that they give the same numbers.

### Three possible answers

```mermaid
flowchart LR
    P[Payment] --> F[Features before this payment] --> M[Fraud probability p]
    M --> D{p above the decline limit?}
    D -->|yes| X[Decline]
    D -->|no| E{"p x (amount + fee) above the review limit?"}
    E -->|yes| R[Send to an analyst]
    E -->|no| A[Approve]
```

The review limit uses **expected loss**, so a likely fraud of $3 may pass while a doubtful payment of $3,000 is checked.

### How the limits are chosen

| Cost | Default |
|---|---|
| Chargeback fee | $15 |
| One analyst review | $4 |
| Declining an honest customer | $12 |
| Reviews the team can do | 60 a day |

`select_thresholds()` tries every useful cut-off on validation data and keeps the cheapest one within the team's capacity. Declining needs 90% precision.

### Promotion gate

A challenger becomes champion only if **all** checks pass: PR-AUC of at least 0.20, alerts within capacity, tested on the same payments as the champion, lower expected cost, and higher PR-AUC. The old champion is kept as `previous`, so going back is quick.

### Late truth

Fraud reports arrive late. Payments from the last 21 days are left out of training, because "no report yet" does not mean "honest".

### Monitoring

PSI measures how far a feature has moved: from 0.1 is moderate, from 0.2 is major. The model's own output is watched in the same way. A fall in quality is reported only when a significance test supports it.

## How the key pieces work

- **No leakage** (`fdm/features/offline.py`, ADR 0001). A feature at `t` uses transactions with
  `ts < t` and labels with `label_ts < t`. `tests/test_no_leakage.py` deletes every row and label after
  a cut-off and asserts earlier features are identical; a hand-worked example pins window edges.
- **No training/serving skew** (`fdm/features/online.py`, ADR 0004). Shared definitions, sums in
  integer cents, and a replay test demanding online == offline for every feature.
- **Thresholds in dollars** (`fdm/training/costs.py`, ADR 0002). Decline above a precision target;
  review when expected loss clears a bar tuned under capacity.
- **Promotion is code** (`fdm/registry/gate.py`, ADR 0003). Same holdout fingerprint, strictly lower
  cost and strictly higher PR-AUC, plus floor and capacity checks; every branch tested.
- **Drift** (`fdm/monitoring/`, ADR 0005). Frozen PSI bins in the bundle; decay judged on recall at the
  operating point with a z-test (design effect for clustered fraud), because PR-AUC and cost move with
  prevalence.

## Design decisions

| Decision | Why |
|---|---|
| Only use what was known at the time | Otherwise the model looks great in tests and fails in real life |
| One place for feature formulas | Training and live scoring give the same numbers, and a test proves it |
| Choose limits by money | Missing a large fraud costs more than checking a small payment |
| Shadow mode | A new model is watched on real traffic with no risk |
| A gate with rules | Nobody can switch models on a feeling |

## Quick start (no Docker, no API key)

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pytest -q                     # 56 tests
fdm --work-dir .fdm-demo demo # full lifecycle, about 1.5-3 minutes on a laptop CPU
cat .fdm-demo/reports/DEMO_RESULTS.md
mlflow ui --backend-store-uri sqlite:///.fdm-demo/mlflow.db   # browse runs, versions, aliases
```

Serve the champion and try it:

```bash
FDM_WORK_DIR=.fdm-demo uvicorn fdm.serving.api:create_app --factory --port 8000
curl -s localhost:8000/score -H 'content-type: application/json' -d '{
  "txn_id": "demo-1", "ts": "2026-07-02T10:00:00", "card_id": "card00042", "device_id": "brand-new",
  "merchant_id": "m0007", "merchant_category": "electronics", "amount": 640, "is_online": true,
  "lat": 51.5, "lon": -0.1}'
```

The same lifecycle as individual steps (what a CronJob or Prefect flow would call): `scripts/lifecycle.sh`.

## Lifecycle demo results (synthetic data, seed 42)

`fdm --work-dir .fdm-demo demo`: 216,560 transactions over 6 months, 2,418 fraud (1.12%), drift
switched on from 2026-05-01. 10 Optuna trials per boosting model; 87 s end to end on a laptop CPU.

**1. v1 is trained before the drift** (labels as of 2026-05-01, rows older than 21 days). Its own
test window (2026-03-27 to 04-10, 17,857 rows, 206 frauds):

| Model | PR-AUC | Recall @ P0.8 | Cost / 1k txn | Savings vs no model | Alerts / day |
|---|---|---|---|---|---|
| Logistic regression | 0.722 | 0.646 | $352.9 | 92.0% | 43.9 |
| LightGBM (selected on validation cost) | 0.815 | 0.791 | $263.7 | 94.0% | 6.9 |

**2. Monitoring v1.** A control window (three weeks before the drift) raises nothing (score PSI
0.001). The drift window (two months, labels as of the end of the data) recommends retraining:

- data drift: PSI > 0.2 on merchant_risk (0.27), card_geo_kmh (0.25), card_geo_km (0.25), device_cnt_24h (0.26);
- performance decay on matured labels: the thresholds catch 56.7% of frauds vs 82.5% on the reference
  (-25.8 points, p < 0.001); PR-AUC 0.603 vs 0.815;
- prediction drift: score PSI only 0.006. The score distribution barely moves while the model gets
  worse, which is why labelled decay checks exist next to PSI.

**3. v2 is retrained** on 2026-03-17 onward (labels as of the end of the data) and registered as
challenger. **4. The gate** scores both on v2's holdout (2026-05-29 to 06-10, 15,268 rows, 218 frauds,
fingerprint `bc83e9465d2ee56f`):

| Model | PR-AUC | Recall @ P0.8 | Cost / 1k txn | Expected cost | Alerts / day |
|---|---|---|---|---|---|
| champion v1 | 0.682 | 0.606 | $585.2 | $8,936 | 11.0 |
| challenger v2 | **0.742** | **0.665** | **$495.0** | **$7,557** | 27.7 |

v2 is cheaper **and** ranks better, so it is promoted; v1 becomes `previous`.

**5. Serving** (`python scripts/api_smoke.py --work-dir .fdm-demo`): 2,000 held-out transactions
replayed through `POST /score` in-process after warming the online store with 204,529 earlier ones,
with v1 scoring in shadow. Server-side latency p50 7.0 ms, p95 8.6 ms, p99 11.5 ms (features + model +
SHAP reasons, Windows laptop, single process, no network). Decisions: 1,947 approve, 46 review,
7 decline; 9 of the 12 frauds in the sample were flagged. Shadow agreement with v1: 97.9%.

On a real dataset you would expect different numbers, different winning features and probably a
harder problem; what carries over is the method.

## CI model-quality gate

`.github/workflows/ci.yml` generates a fixed-seed dataset (seed 7, 1,200 customers, 120 days, about
86k transactions), trains with 3 Optuna trials and runs `fdm evaluate` on the time-based holdout.
The build fails if PR-AUC < 0.75, cost per 1k transactions > $300 or savings < 85%. Measured locally
(synthetic data, seed 7): selected LightGBM PR-AUC 0.893, $84 per 1k, 97.6% savings (about 25 s).
The same job then runs `fdm demo --quick` with MLflow. Other jobs: lint, mypy, tests, the registry
contract against a real Postgres-backed MLflow, and the Docker build.

## CLI

```text
fdm generate     --seed --customers --days --drift-start-day   synthetic data (+ label events)
fdm features                                                   offline store (parquet)
fdm train        --as-of --window-start --trials --models       LR + LightGBM, MLflow runs
fdm evaluate     --model --split --min-pr-auc --max-cost-per-1k exit 1 on gate failure
fdm register     --model latest                                 version + model card, alias challenger
fdm promote      [--dry-run]                                    champion/challenger gate
fdm monitor      --start --end --as-of [--fail-on-drift]        drift report (md/html/json), exit 3
fdm score-batch  --input --output                               offline batch scoring
fdm train-public --csv creditcard.csv                           same training core on the public layout
fdm serve | fdm demo [--quick]
```

Global flags: `--work-dir` (default `.fdm`), `--registry mlflow|local`.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/score` | features -> score, decision, top SHAP reasons, latency; challenger scored in shadow |
| POST | `/explain` | same without updating state, plus an analyst case note |
| POST | `/labels` | ingest delayed chargebacks (feeds merchant risk) |
| GET | `/model`, `/shadow/summary` | loaded versions; champion vs challenger agreement |
| GET | `/healthz`, `/readyz`, `/metrics` | probes; Prometheus |
| POST | `/admin/reload` | reload aliases from the registry (`X-Admin-Token`) |

## Optional LLM touch

`/explain` turns SHAP reasons into a short case note. The default writer is a deterministic template.
`FDM_LLM_PROVIDER=claude` uses `claude-opus-5-5` via `client.beta.messages.create` (adaptive thinking,
`effort: low`, server-side fallback beta, cached system prompt, `stop_reason` checked, template fallback
on refusal or error). The LLM never changes a score or decision. Tests use a fake client; no live call
was made while building this repo.

## Public dataset adapter

`fdm train-public --csv path/to/creditcard.csv` trains the same models, calibration, thresholds and
metrics on the well-known `Time, V1..V28, Amount, Class` layout. Nothing is downloaded. That file has
no card, device or merchant ids, so the entity features do not apply there; it was only tested on a
randomly generated file in the same layout.

## Configuration

`FDM_`-prefixed environment variables (`fdm/config.py`, `.env.example`): work dir, registry backend and
MLflow URI, cost model (`FDM_CHARGEBACK_FEE`, `FDM_REVIEW_COST`, `FDM_FALSE_DECLINE_COST`,
`FDM_ALERTS_PER_DAY`, `FDM_DECLINE_PRECISION`), `FDM_LABEL_MATURITY_DAYS`, gate margins, shadow mode,
LLM provider.

<details>
<summary>All 27 settings with their defaults</summary>

From [`fdm/config.py`](fdm/config.py):

| Environment variable | Default | Notes |
|---|---|---|
| `FDM_ENV` | `dev` |  |
| `FDM_SERVICE_NAME` | `fraud-detection-mlops` |  |
| `FDM_WORK_DIR` | `.fdm` |  |
| `FDM_REGISTRY_BACKEND` | `mlflow` |  |
| `FDM_MLFLOW_TRACKING_URI` | empty | empty -> sqlite:///<work_dir>/mlflow.db |
| `FDM_MLFLOW_EXPERIMENT` | `fraud-detection` |  |
| `FDM_REGISTERED_MODEL_NAME` | `fraud-detector` |  |
| `FDM_CHARGEBACK_FEE` | `15.0` |  |
| `FDM_REVIEW_COST` | `4.0` |  |
| `FDM_FALSE_DECLINE_COST` | `12.0` |  |
| `FDM_ALERTS_PER_DAY` | `60.0` |  |
| `FDM_DECLINE_PRECISION` | `0.9` |  |
| `FDM_LABEL_MATURITY_DAYS` | `21` |  |
| `FDM_GATE_MIN_PR_AUC_GAIN` | `0.0` |  |
| `FDM_GATE_MIN_COST_REDUCTION_PCT` | `0.0` |  |
| `FDM_GATE_FLOOR_PR_AUC` | `0.2` |  |
| `FDM_SHADOW_ENABLED` | `True` |  |
| `FDM_SHADOW_ALIAS` | `challenger` | registry alias scored in shadow mode ("previous" to watch the old champion) |
| `FDM_SHADOW_LOG_PATH` | `shadow_log.jsonl` |  |
| `FDM_ONLINE_WARMUP_PATH` | empty | optional parquet of recent transactions to replay into the online store |
| `FDM_TOP_REASONS` | `3` |  |
| `FDM_ADMIN_TOKEN` | empty | required in X-Admin-Token for POST /admin/reload when set |
| `FDM_LLM_PROVIDER` | `fake` |  |
| `FDM_LLM_MODEL` | `claude-opus-5-5` |  |
| `FDM_LLM_EFFORT` | `low` |  |
| `FDM_LLM_MAX_TOKENS` | `2000` |  |
| `FDM_SEED` | `42` |  |

</details>

## Project layout

```text
fdm/data/          generator, label-delay helpers, public CSV adapter
fdm/features/      definitions, offline, online, offline store
fdm/training/      split, models + bundle, tuning, costs, metrics, train
fdm/registry/      ports, MLflow + local adapters, gate, model cards
fdm/serving/       FastAPI app, scorer + shadow log, schemas
fdm/monitoring/    PSI, drift report
fdm/llm/           case notes (fake / Claude)
fdm/pipeline/      CLI steps, lifecycle demo
scripts/           lifecycle.sh, api_smoke.py
deploy/            k8s manifests, Prometheus config
docs/              ARCHITECTURE, ADRs, MODEL_CARD_TEMPLATE, INTERVIEW_GUIDE
```

## What is and isn't verified

- Verified locally (Windows, Python 3.13): ruff, mypy, the test suite, the CI quality-gate commands,
  `fdm demo` (full and `--quick`) with MLflow on sqlite, and `scripts/api_smoke.py`.
- Not verified: the Docker image build, docker-compose (MLflow server on Postgres), the Kubernetes
  manifests, the dev container, the Postgres registry test (skipped locally, runs in CI / the dev
  container), GitHub Actions themselves, Python 3.12 specifically, and any live Claude call.
- Known gaps: no shared (Redis) online store, so the HPA should not scale past one replica for
  stateful velocity features until one exists; no auth on `/score`; simple cost model; drift
  thresholds are conventions.

## Run in a dev container

Needs Docker Desktop and VS Code with the **Dev Containers** extension (or the `devcontainer` CLI).
Open the repo and choose **Reopen in Container**. It creates a virtualenv at `/home/vscode/.venv`,
installs the project, and starts Postgres next to it on `localhost`, so the commands below work as-is:

```bash
pytest -q          # includes the MLflow registry contract against the real Postgres
mlflow server --port 5000 --artifacts-destination ./mlartifacts &   # Postgres-backed (MLFLOW_BACKEND_STORE_URI)
FDM_MLFLOW_TRACKING_URI=http://localhost:5000 fdm demo --quick
```

Ports forwarded to your machine: 8000 (API), 5000 (MLflow UI). The same setup is built and tested in
CI (`.github/workflows/devcontainer.yml`).

## Built with

Python 3.12 · scikit-learn · LightGBM · Optuna · MLflow · DuckDB · pandas · FastAPI · Pydantic ·
structlog · Prometheus · Docker · Kubernetes · GitHub Actions · Anthropic Claude API (optional).

Design decisions are documented in `docs/`.

## Glossary

| Word | Meaning |
|---|---|
| **Feature** | One fact about a payment that the model uses |
| **Champion and challenger** | The active model, and the new one that wants its place |
| **Drift** | When new data stops looking like the training data |
| **Calibration** | Making "20% risk" really mean 20 out of 100 |
| **Threshold** | The limit where the decision changes |
| **Chargeback** | When a customer reports a payment as fraud |

## License

MIT
