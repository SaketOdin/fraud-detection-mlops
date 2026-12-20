# ADR 0003: Champion/challenger promotion as tested code on a shared holdout

**Status:** Accepted

## Context
"The new model has a better test score" is not a promotion criterion when each model reports on its
own test window: windows differ in fraud mix and label maturity, so the numbers are not comparable.
Manual promotion in the MLflow UI is also unauditable.

## Decision
`fdm promote` rebuilds the **challenger's** holdout (its test window, labels as of its `as_of`)
from the offline store and scores both champion and challenger on exactly those rows. The pure
function `fdm.registry.gate.decide` promotes only if:

* the holdout fingerprints match (sha256 of sorted txn ids + labels);
* challenger expected cost < champion cost x (1 - `min_cost_reduction_pct`);
* challenger PR-AUC > champion PR-AUC + `min_pr_auc_gain` (a tie is not a win);
* challenger PR-AUC >= an absolute floor and its alert volume is within capacity (+25%).

With no champion, only the absolute checks apply. Registry aliases implement the result:
`champion` serves, `challenger` shadows, `previous` allows a one-command rollback. The decision,
with every check and number, is written to the model card and `reports/promotion_v<N>.json`.

## Consequences
* (+) `tests/test_gate.py` covers each branch (tie, cheaper-but-worse, better-but-costlier, margins,
  holdout mismatch, first model).
* (+) Both conditions are required: PR-AUC alone can favour a model that ranks better but whose
  thresholds cost more; cost alone can be gamed by a lucky window.
* (-) The challenger's holdout is recent data the champion never saw, which is the point, but it is
  small (two weeks); a challenger can lose by noise. Margins default to 0; raise them once the
  variance is known (e.g. by bootstrapping the holdout).
* (-) Shadow-mode agreement is logged but not yet an input to the gate.
