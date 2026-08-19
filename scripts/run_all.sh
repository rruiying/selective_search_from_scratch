#!/usr/bin/env bash
set -euo pipefail

bash scripts/download_voc.sh
python scripts/prepare_voc.py

python scripts/generate_proposals.py \
    --config configs/train_voc07.yaml

python scripts/extract_features.py \
    --config configs/train_voc07.yaml

bash scripts/train.sh
bash scripts/retrain.sh
bash scripts/evaluate.sh
