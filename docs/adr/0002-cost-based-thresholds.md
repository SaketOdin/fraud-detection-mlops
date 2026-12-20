# ADR 0002: Pick thresholds by expected cost under analyst capacity, not by F1 or 0.5

**Status:** Accepted

## Context
At a ~1% base rate a 0.5 threshold flags almost nothing, and F1-optimal thresholds ignore that a
missed $2,000 fraud and a missed $2 fraud are different, that analyst time costs money, and that a
fraud team can only review so many alerts a day. The business question is "which policy loses the
least money with the people we have".

## Decision
Two thresholds on the calibrated probability, chosen on the validation window:

* **decline** (automatic): the lowest threshold whose validation precision reaches
  `decline_precision` (0.90 default) with at least 3 frauds above it; otherwise never auto-decline.
* **review** (analyst queue): on **expected loss** `p x (amount + fee)`, not on `p`, because costs are
  example-dependent (5% on a $2,000 purchase is worth a review; 30% on $3 is not). With perfect
  calibration and no capacity limit the optimum is `expected loss >= review_cost`; in practice the bar
  is found by exhaustive search over distinct expected-loss values of non-declined rows,
  minimising `missed fraud (amount + chargeback fee) + review_cost x reviews + false_decline_cost x
  legit declines`, subject to `reviews / day <= alerts_per_day`.

Expected cost, cost per 1,000 transactions and savings vs no model are first-class metrics next to
PR-AUC and recall at fixed precision, in training, in the promotion gate and in the CI gate.

## Consequences
* (+) Thresholds change when the economics change (`FDM_REVIEW_COST`, `FDM_ALERTS_PER_DAY`, ...)
  without retraining. `tests/test_costs_metrics.py` checks the cost arithmetic by hand and that more
  capacity never yields a worse policy.
* (+) Calibration matters and is measured (Brier, equal-mass ECE): costs are computed on
  probabilities, so class weights are undone by Platt scaling on the validation window.
* (-) The cost model is simple: it assumes analysts catch every reviewed fraud and that a declined
  fraud costs nothing. Both are knobs worth adding with real data.
* (-) Thresholds tuned on one window can overshoot capacity on the next; the promotion gate allows
  25% tolerance and monitoring reports alerts per day.

## History
The first version reviewed on `p >= t`. In the drift demo the retrained model ranked clearly better
(PR-AUC 0.74 vs 0.68) yet lost the gate on cost, because a single probability threshold filled the
analyst queue with low-value transactions. Switching to the amount-aware rule fixed the policy, not
the model, and lowered cost for both models.
