#!/usr/bin/env bash
# Initial + hard-negative-mined SVM training from cached features.
#
# Prerequisites: `make proposals`, a vocabulary, and `make features`.
# Usage: bash scripts/train.sh [config] [split]
set -euo pipefail
CONFIG="${1:-configs/voc07_smoke.yaml}"
SPLIT="${2:-trainval}"
PY="${PYTHON:-python}"

echo "Training detectors: config=$CONFIG split=$SPLIT"
$PY scripts/train_detector.py --config "$CONFIG" --split "$SPLIT"
