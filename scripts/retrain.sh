#!/usr/bin/env bash
# Re-run training with a different number of hard-negative mining rounds.
#
# NOTE: this is NOT "resuming" a previous run. Each round refits the SVM from
# scratch on positives + initial negatives + all accumulated hard negatives, as
# ICCV 2011 / IJCV 2013 Section 4 describe. Existing per-round checkpoints are
# kept; new ones are written alongside.
#
# Usage: bash scripts/retrain.sh [config] [rounds]
set -euo pipefail
CONFIG="${1:-configs/voc07_smoke.yaml}"
ROUNDS="${2:-2}"
PY="${PYTHON:-python}"

echo "Retraining with $ROUNDS hard-negative round(s): config=$CONFIG"
$PY -m experiments.hard_negative_ablation --config "$CONFIG" --rounds "$ROUNDS"
