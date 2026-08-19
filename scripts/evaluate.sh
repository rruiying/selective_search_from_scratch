#!/usr/bin/env bash
set -euo pipefail

python -m experiments.proposal_recall \
    --config configs/experiments/exp02_proposal_recall.yaml

python -m experiments.full_voc_detection \
    --config configs/experiments/exp04_full_detection.yaml
