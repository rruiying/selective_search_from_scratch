#!/usr/bin/env bash
set -euo pipefail

python -m training.hard_negative_mining \
    --config configs/train_voc07.yaml

python -m training.retrain_svm \
    --config configs/train_voc07.yaml
