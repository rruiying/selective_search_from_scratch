#!/usr/bin/env bash
set -euo pipefail

python -m training.build_vocabulary \
    --config configs/train_voc07.yaml

python -m training.train_svm \
    --config configs/train_voc07.yaml
