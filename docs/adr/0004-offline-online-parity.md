# ADR 0004: Two feature implementations, one definition module, a parity test

**Status:** Accepted

## Context
Training needs features for millions of historical rows at once (vectorised, sorted, prefix sums);
serving needs them for one transaction in a millisecond from per-entity state. One implementation
cannot be good at both, and two implementations drift apart: classic training/serving skew.

## Options
1. Serve by recomputing the offline function over the entity's recent history per request.
2. Compute features only online and log them for training (no backfill possible).
3. Two implementations that share constants and formulas, plus a replay test.

## Decision
Option 3. `fdm/features/definitions.py` owns the feature list, windows, caps, smoothing constants
and scalar formulas (haversine, speed, merchant risk, amount ratio). `offline.py` vectorises them;
`online.py` keeps per-entity deques of `(ts, cents)`, last location, devices seen per card and
merchant counters. Velocity sums are accumulated in integer cents on both sides so they match
exactly. `tests/test_feature_parity.py` replays 6,000 transactions and their label events through
the online store and requires every feature to equal the offline table (1e-9 tolerance, which only
geo trigonometry needs). The offline store (parquet queried through DuckDB) and the bundle record a
`FEATURE_VERSION`; serving refuses a model trained on another version.

## Consequences
* (+) Skew is a failing test, not a production incident.
* (+) Scoring reads state, then ingests the transaction, so a request at `t` sees exactly what the
  offline rule allows.
* (-) Two code paths to change for each new feature (the test makes forgetting one impossible).
* (-) The in-memory store is per replica. Horizontal scaling needs a shared store (Redis sorted
  sets per entity behind the same `OnlineFeatureStore` port); that adapter is not built.
