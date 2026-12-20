# ADR 0005: PSI with frozen reference bins, score drift, and a significance-tested decay check

**Status:** Accepted

## Context
Fraud labels lag by days to weeks, so performance metrics on last week's traffic are both late and
biased. We need early signals that do not need labels, and a confirmation that does, and the
confirmation must not cry wolf on every quiet month.

## Options
* KS / Wasserstein per feature: sensitive at large n (everything is "significant"), unbounded scale.
* Classifier-based drift detection: powerful, but heavy and hard to explain per feature.
* PSI per feature: bounded-ish, well-known thresholds in credit risk (0.1 / 0.2), explainable.
* For decay: PR-AUC or cost per 1k transactions vs the reference, or recall at the operating point.

## Decision
* **Data drift**: PSI per feature against bins frozen at training time from the model's test window
  and stored in the bundle (deciles for continuous features, one bin per value for flags, hour and
  category). Alerts consider the model's 15 most important features (mean |SHAP|).
* **Prediction drift**: PSI of the calibrated score distribution plus mean-score shift.
* **Performance decay**: on the matured part of the window, the share of frauds the frozen
  thresholds still catch (recall at the operating point) versus the test window. Alert only when the
  drop is >= 10 points **and** a one-sided two-proportion z-test gives p < 0.05, with the variance
  inflated by a design effect of 2 because frauds arrive in correlated bursts. At least 10 labelled
  frauds are required. PR-AUC, ROC-AUC, savings and cost per 1k are reported alongside.
* Retraining is recommended on major data drift in an important feature, major prediction drift, or
  decay.

## Why not PR-AUC or cost for the decay rule
The first version alerted on a 15% PR-AUC drop or a 30% cost-per-1k increase, and it raised a false
alarm on the pre-drift control window: that window simply had more fraud (cost per transaction
rises with prevalence) and, in the small CI dataset, less (PR-AUC's baseline *is* the prevalence).
Recall among frauds does not depend on prevalence. A plain binomial test still fired on the small
dataset because one collusion episode contributes ~15 correlated frauds; the design effect fixes
that without hiding a real drop (the drift window still alerts with p ~ 0.02 in the quick demo).

## Consequences
* (+) Monitoring needs only the bundle and the new window, not the training data.
* (+) Cumulative features drift by construction; a merchant transaction counter was removed from the
  feature set after the drift report flagged it (it encoded calendar time).
* (+) `fdm demo` runs a control window (three weeks before the drift) and the drift window through
  the same rules; the summary shows both.
* (-) PSI misses shifts inside a bin and interactions; score PSI can stay flat while performance
  decays, because fraudsters change tactics while legit traffic barely moves. In the demo the
  labelled decay check, not score PSI, is what confirms the drift, which is why both exist.
* (-) Thresholds (0.1 / 0.2 PSI, 10 points, design effect 2) are conventions, not tuned on real alert
  outcomes. A per-card cluster bootstrap would replace the fixed design effect with real data.
