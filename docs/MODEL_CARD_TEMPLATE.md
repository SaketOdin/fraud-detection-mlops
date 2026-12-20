# Model card template

Every registered version gets a card rendered from its bundle by `fdm/registry/model_card.py`
(`fdm register` writes it; `fdm promote` re-renders it with the gate decision). The card is stored
three ways: as an MLflow run artifact (`model/MODEL_CARD_v<N>.md`), as the registered version's
description, and under `<work_dir>/reports/model_cards/`. The `##` sections below are the
contract: `tests/test_model_card.py` fails if the renderer and this template drift apart.

Every card opens with a banner stating the training data is synthetic and naming the generator seed.

## Model details

Registered name and version, model id, family (logistic regression / LightGBM), calibration
method, feature version and count, creation time.

## Intended use

What decisions the score drives (approve / review / decline with reasons), who consumes it
(an analyst queue), and explicit out-of-scope uses.

## Training data

Data source (synthetic generator + seed, or the user-supplied public CSV), the `as_of` time whose
labels were used, the label-maturity window, and a table of split boundaries with row and fraud
counts.

## Features

Feature families and the point-in-time rule they obey (only events strictly before the
transaction; labels only once they have arrived).

## Training procedure

Time-based split, class-imbalance handling, calibration, tuned hyper-parameters and search budget.

## Evaluation

Validation and test metrics side by side: PR-AUC, ROC-AUC, recall at precision 0.8 / 0.5,
expected cost, cost with no model, savings, cost per 1k transactions, alerts per day, recall and
precision at the chosen thresholds, Brier score, ECE, rows and fraud counts.

## Decision thresholds and cost model

Review and decline thresholds, the cost assumptions they were optimised for (chargeback fee,
analyst cost per review, false-decline cost), the alert-capacity constraint and the decline
precision target.

## Explanations

Top global features by mean |SHAP| on the test window, with plain-English meanings. Per-decision
reasons use the same SHAP values.

## Promotion

The champion/challenger gate outcome: promoted or rejected, the holdout fingerprint, and every
check with its numbers. "Not evaluated yet" until `fdm promote` runs.

## Limitations and risks

Synthetic-data caveat, label delay and label noise, adaptation speed of label-based features,
dependence of thresholds on cost assumptions, fairness considerations for real deployments.

## Monitoring

Reference window size, drift metrics (PSI per feature, score PSI, performance decay on matured
labels) and the retraining trigger.
