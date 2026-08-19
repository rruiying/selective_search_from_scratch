#!/usr/bin/env bash
# End-to-end smoke run of the ENTIRE pipeline on a tiny synthetic dataset.
#
# NOT A PAPER REPRODUCTION. It exists to prove that every stage connects:
# proposals -> vocabulary -> features -> SVM -> hard-negative mining ->
# detection -> VOC AP. It needs no network and finishes in seconds.
#
# Usage:  bash scripts/run_smoke.sh [workdir]
set -euo pipefail

WORK="${1:-outputs/smoke}"
VOC="$WORK/data/raw/SyntheticVOC/VOC2007"
CONFIG="$WORK/config.yaml"
PY="${PYTHON:-python}"

echo "=== 0/7  synthetic dataset ==="
$PY scripts/make_synthetic_voc.py --root "$VOC" --images 8

# A smoke config pointed at the synthetic dataset.
mkdir -p "$WORK"
$PY - "$VOC" "$CONFIG" <<'PYEOF'
import sys, yaml
voc, out = sys.argv[1], sys.argv[2]
config = yaml.safe_load(open("configs/voc07_smoke.yaml"))
config["dataset"]["root"] = voc
config["dataset"]["name"] = "SyntheticVOC"
yaml.safe_dump(config, open(out, "w"), sort_keys=False)
print(f"smoke config -> {out}")
PYEOF

echo "=== 1/7  Selective Search proposals ==="
$PY scripts/generate_proposals.py --config "$CONFIG" --split trainval --cache-root "$WORK/cache/proposals"
$PY scripts/generate_proposals.py --config "$CONFIG" --split test     --cache-root "$WORK/cache/proposals"

echo "=== 2/7  visual vocabulary ==="
$PY -m training.build_vocabulary \
  --image-dir "$VOC/JPEGImages" --descriptor sift --size 32 \
  --max-descriptors 2000 --step 8 --output "$WORK/checkpoints/vocabularies/sift.npz"

echo "=== 3/7  proposal features ==="
for split in trainval test; do
  $PY scripts/extract_features.py --config "$CONFIG" --split "$split" \
    --vocabulary "$WORK/checkpoints/vocabularies/sift.npz" \
    --proposal-cache "$WORK/cache/proposals" --cache-root "$WORK/cache/features" \
    --max-proposals 40
done

echo "=== 4/7  initial SVM + hard-negative mining ==="
$PY scripts/train_detector.py --config "$CONFIG" --split trainval \
  --feature-cache "$WORK/cache/features" --output-dir "$WORK/checkpoints/svm"

echo "=== 5/7  detection ==="
$PY scripts/run_detection.py --config "$CONFIG" --split test \
  --feature-cache "$WORK/cache/features" --models "$WORK/checkpoints/svm" \
  --output-dir "$WORK/detections"

echo "=== 6/7  VOC AP / mAP ==="
$PY scripts/evaluate_detection.py --config "$CONFIG" --split test \
  --detections "$WORK/detections" --output "$WORK/metrics/detection.json"

echo "=== 7/7  proposal recall ==="
$PY -m experiments.proposal_recall --config "$CONFIG" --split test \
  --proposal-cache "$WORK/cache/proposals" --output-root "$WORK/experiments"

echo
echo "SMOKE RUN COMPLETE -- results in $WORK"
echo "Reminder: the smoke configuration is NOT a paper reproduction."
