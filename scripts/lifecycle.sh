#!/usr/bin/env bash
# The lifecycle demo as individual CLI steps (what an orchestrator or CronJob would call).
# Synthetic data. Usage: bash scripts/lifecycle.sh [work_dir]
set -euo pipefail
WD="${1:-.fdm-lifecycle}"
FDM="fdm --work-dir $WD"

$FDM generate --seed 42 --customers 2000 --days 182 --drift-start-day 120
$FDM features

# v1: trained before the drift, labels as known on 2026-05-01
$FDM train --as-of 2026-05-01 --trials 10 --prefix v1
$FDM register
$FDM promote                       # first model: absolute checks only

# a month later: monitor the champion on the drift period (exit code 3 = retraining recommended)
set +e
$FDM monitor --start 2026-05-01 --as-of 2026-07-02 --name drift_after --fail-on-drift
status=$?
set -e

if [ "$status" -eq 3 ]; then
  echo "drift detected -> retraining" >&2
  $FDM train --window-start 2026-03-17 --trials 10 --prefix v2
  $FDM register                    # becomes the challenger (shadow mode in serving)
  $FDM promote                     # champion/challenger gate on the challenger's holdout
fi
