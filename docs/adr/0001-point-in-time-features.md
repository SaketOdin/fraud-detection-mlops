# ADR 0001: Point-in-time features with a strict "before t" rule and label maturity

**Status:** Accepted

## Context
Fraud features are aggregates over an entity's history (velocity per card / device / merchant,
time since last transaction, geo jump, merchant fraud rate). Computed naively over the whole table
they silently include the current transaction, later transactions, or labels that had not arrived
yet at scoring time. The model then looks excellent offline and fails in production. Labels make
it worse: chargebacks arrive days to weeks after the transaction, so "is this merchant risky" at
time `t` can only use frauds *reported* before `t`.

## Options
1. Pandas `rolling` windows over the full table, labels joined by transaction.
2. A feature platform (Feast / Tecton) with its point-in-time join.
3. Own implementation with one explicit rule, enforced by tests: a feature for a transaction at
   `t` uses only transactions with `ts < t` and label events with `label_ts < t`.

## Decision
Option 3. Windows are closed on the left, `[t - w, t)`. Timestamps are made unique at generation
(1 µs tie-break) so "strictly before" is unambiguous. Merchant risk is a smoothed rate:
`(fraud labels known before t + prior x 50) / (past transactions + 50)`. Training windows only
include rows older than `as_of - label_maturity_days`, using labels as observed at `as_of`.

## Consequences
* (+) `tests/test_no_leakage.py` proves it: features for rows before a cut-off are identical when
  every later row and later label is deleted; flipping all labels changes no feature; a hand-worked
  example pins window edges and label timing.
* (+) Merchant risk adapts as labels land, the same way it would in production.
* (-) Recent windows are biased: frauds not yet charged back look legit. Monitoring therefore only
  computes performance on matured rows.
* (-) A platform would give us a registry of feature definitions, backfills and materialisation for
  free; at this scale the explicit code is easier to read and test. The port is narrow enough to
  swap in later.
