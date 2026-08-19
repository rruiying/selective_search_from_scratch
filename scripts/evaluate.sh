#!/usr/bin/env bash
# Detection on the test split followed by VOC AP / mAP evaluation.
#
# Usage: bash scripts/evaluate.sh [config] [split]
set -euo pipefail
CONFIG="${1:-configs/voc07_smoke.yaml}"
SPLIT="${2:-test}"
PY="${PYTHON:-python}"

echo "Detecting: config=$CONFIG split=$SPLIT"
$PY scripts/run_detection.py --config "$CONFIG" --split "$SPLIT"

echo "Evaluating (PASCAL VOC 2007 protocol):"
$PY scripts/evaluate_detection.py --config "$CONFIG" --split "$SPLIT"

echo "Proposal recall:"
$PY -m experiments.proposal_recall --config "$CONFIG" --split "$SPLIT"
