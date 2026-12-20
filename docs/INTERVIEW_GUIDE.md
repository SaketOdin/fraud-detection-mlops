# Interview guide: questions you should be able to answer about this project

Read `ARCHITECTURE.md` and the ADRs first, then practise these out loud. Each answer points at the
file where the idea lives so you can show the code.

## Framing

**Q: Why a classic-ML project when everything is LLMs now?**
Most money-moving ML in production is still tabular: fraud, credit, churn, pricing, ranking. The hard
parts there are not the model but time (leakage, label delay, drift), money (thresholds, capacity),
and operations (registry, promotion, monitoring). This repo is about those parts. The LLM appears
only where it helps a human: turning SHAP reasons into a case note (`fdm/llm/case_notes.py`).

**Q: The data is synthetic. Why should anyone trust the numbers?**
They should not trust them as evidence of real-world performance, and the README says so next to
every number. What the synthetic data buys is *ground truth about the mechanisms*: I planted card
testing, account takeover, collusion rings and amount anomalies, switched drift on at a known day,
and can check that leakage tests, parity tests, drift detection and the gate react the way they
should. On real data the same pipeline runs; the public-CSV adapter shows the training core on a
real dataset's layout (`fdm/data/public_adapter.py`).

## Features and leakage

**Q: What is point-in-time correctness and how do you prove it?** (`fdm/features/offline.py`, ADR 0001)
A feature at time `t` may only use events strictly before `t`, including labels, which arrive late.
`tests/test_no_leakage.py` recomputes features after deleting every row and label at or after a
cut-off and asserts the earlier features are identical; flips all labels and asserts nothing
changes; and pins window edges in a hand-worked example (a transaction exactly one hour old is in
the 1-hour window, one second older is out).

**Q: How does label delay affect training?** (`fdm/training/split.py`)
Two ways. Features: merchant risk counts only frauds whose chargeback arrived before `t`. Labels:
training at `as_of` only uses rows older than `as_of - 21 days`, with labels as observed at
`as_of`. Train on fresh rows and you teach the model that not-yet-reported fraud is legit.

**Q: What is training/serving skew and how do you prevent it?** (`fdm/features/online.py`, ADR 0004)
Features computed differently offline and online. Here both implementations import windows,
constants and formulas from `definitions.py`; sums are in integer cents; and
`tests/test_feature_parity.py` replays a stream through the online store and demands equality with
the offline table for every feature. Plus a `FEATURE_VERSION` check at model load.

**Q: Which feature did you remove and why?**
A cumulative merchant transaction count. It grows with time, so it drifts by construction and lets
the model learn the calendar. The drift report flagged it on the first run.

## Modelling

**Q: Why logistic regression and LightGBM?**
LR is the baseline and a sanity check (signed-log + scaling, class weights, exact linear SHAP);
LightGBM handles interactions (new device x high amount x night) and heavy tails without manual
work, installs from wheels on Windows and Linux, and has native TreeSHAP. Model choice is on
validation expected cost, not on test.

**Q: How do you handle a 1% positive rate?** (`fdm/training/models.py`)
Class weights / `scale_pos_weight` (tuned by Optuna) so the learner pays attention to positives,
then Platt calibration on the time-later validation window to get real probabilities back. I do not
resample: it distorts time order and probability scale for no gain with boosting. Metrics are
PR-AUC and recall at fixed precision, not accuracy or ROC-AUC alone.

**Q: Why calibrate, and why Platt not isotonic?**
Thresholds are set on money, so probabilities must mean what they say. Platt is monotone (ranking
metrics unchanged) and stable with the few hundred positives in a validation window; isotonic is
available but step-wise with ties. Calibration is checked with Brier and equal-mass ECE.

**Q: How did you tune hyper-parameters without overfitting the test set?** (`fdm/training/tuning.py`)
Trees early-stop on the tail of the training window; Optuna ranks trials on the validation window;
the test window is touched once, for reporting. Budget is small on purpose (10 trials in the demo,
3 in CI) and the default parameters are always trial 0.

## Decisions and money

**Q: How do you pick the threshold?** (`fdm/training/costs.py`, ADR 0002)
Two thresholds. Auto-decline at the lowest score with validation precision >= 0.9. Review when the
*expected loss in dollars*, p x (amount + fee), clears a bar chosen by minimising expected cost (missed fraud amount + chargeback fee, analyst cost per alert, false-decline
friction) subject to alerts per day <= capacity. If review cost doubles or the team halves, the
thresholds move without retraining.

**Q: Why is the analyst queue sometimes far below capacity?**
Because past a point each extra alert costs more ($4 of analyst time) than the expected fraud it
catches. Capacity is a constraint, not a target.

## Registry, promotion, serving

**Q: How does a model get to production?** (`fdm/pipeline/steps.py`, `fdm/registry/gate.py`, ADR 0003)
Train -> MLflow run -> `register` creates a version with a model card and the `challenger` alias ->
serving shadows it -> `promote` scores champion and challenger on the challenger's holdout (same rows,
same labels, fingerprint checked) and moves `champion` only if the challenger is strictly cheaper and
strictly better on PR-AUC, above a floor and within capacity. The old champion becomes `previous`.

**Q: What is shadow mode for?** (`fdm/serving/scorer.py`)
To see the challenger on live traffic with zero customer impact: it scores the same feature vector
after the response is sent, and we log agreement and flag rates. It catches problems a holdout cannot:
latency, feature availability, decision-volume surprises.

**Q: What would you change to run this at 5,000 TPS?**
A shared online store (Redis sorted sets per entity) behind the existing port, so replicas agree on
velocity; precomputed per-entity aggregates instead of deque scans for hot merchants; model loaded once
per worker with LightGBM's C API or ONNX/Treelite; shadow scoring moved to a queue consumer; and
labels arriving through a stream instead of an HTTP endpoint.

## Monitoring and retraining

**Q: How do you know the model is degrading before labels arrive?** (`fdm/monitoring/`, ADR 0005)
PSI per important feature and on the score distribution against bins frozen at training time. They
are early warnings. The confirmation is the recall of the frozen thresholds on the matured part of the
window, tested for significance (PR-AUC and cost per transaction move with fraud prevalence, so they
are reported but not alerted on). In the demo, PSI > 0.2 appears on merchant risk, geo and device
velocity, the decay check confirms it (recall 82.5% -> 56.7%), and the score distribution itself barely
moves (score PSI 0.006). That is why you need both. A control window before the drift raises nothing.

**Q: When do you retrain?**
On a recommendation from monitoring (major drift on an important feature, major score drift, or
decay), on a schedule as a floor, never automatically into production: retraining produces a
challenger and the gate decides.

## Things that are deliberately not here

* A feature platform (Feast/Tecton): the explicit code is easier to review at this size.
* Deep learning / graph models for collusion rings: merchant risk from past labels catches rings
  slowly; a graph feature (cards shared between merchants) would be the next step.
* Real-time label streaming, Redis, authentication on `/score`: listed in `ARCHITECTURE.md` section 9.
