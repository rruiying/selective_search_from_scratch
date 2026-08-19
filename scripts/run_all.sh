#!/usr/bin/env bash
# Full reproduction pipeline, in dependency order.
#
#   VOC download -> preparation -> proposals -> vocabulary -> features
#   -> initial SVM + hard-negative mining -> detection -> VOC AP/mAP
#   -> proposal-recall experiment
#
# Fails fast; never deletes caches or checkpoints (re-runs reuse them, and a
# configuration change is reported rather than silently ignored -- pass --force
# to the individual scripts to regenerate).
#
# Usage:
#   bash scripts/run_all.sh                          # ICCV 2011 configuration
#   bash scripts/run_all.sh configs/ijcv2013.yaml
#   PYTHON=$(which python) bash scripts/run_all.sh
#
# COST: with a paper configuration this is a multi-day, multi-hundred-gigabyte
# run. Verify the plumbing first with:  bash scripts/run_smoke.sh
set -euo pipefail

CONFIG="${1:-configs/iccv2011.yaml}"
PY="${PYTHON:-python}"

$PY - "$CONFIG" <<'PYEOF'
import sys, yaml
config = yaml.safe_load(open(sys.argv[1]))
print(f"configuration : {config.get('name')} ({config.get('paper')})")
PYEOF

echo "=== 1/8  download VOC (skipped if already present) ==="
bash scripts/download_voc.sh

echo "=== 2/8  verify dataset ==="
$PY scripts/prepare_voc.py

echo "=== 3/8  Selective Search proposals ==="
$PY scripts/generate_proposals.py --config "$CONFIG" --split trainval
$PY scripts/generate_proposals.py --config "$CONFIG" --split test

echo "=== 4/8  visual vocabularies ==="
$PY - "$CONFIG" <<'PYEOF'
import subprocess, sys, yaml
from pathlib import Path
config = yaml.safe_load(open(sys.argv[1]))
recognition = config.get("recognition", {})
images = Path(config["dataset"]["root"]) / "JPEGImages"
for descriptor in recognition.get("descriptors", ["sift"]):
    output = Path("checkpoints/vocabularies") / f"{config['name']}_{descriptor}.npz"
    if output.exists():
        print(f"  [skip] {output} already exists")
        continue
    subprocess.run(
        [sys.executable, "-m", "training.build_vocabulary",
         "--image-dir", str(images), "--descriptor", descriptor,
         "--size", str(recognition.get("vocabulary_size", 4096)),
         "--method", "minibatch_kmeans",
         "--output", str(output)],
        check=True,
    )
PYEOF

echo "=== 5/8  proposal features ==="
VOCAB_ARGS=$($PY - "$CONFIG" <<'PYEOF'
import sys, yaml
from pathlib import Path
config = yaml.safe_load(open(sys.argv[1]))
name = config["name"]
print(" ".join(
    f"--vocabulary checkpoints/vocabularies/{name}_{d}.npz"
    for d in config.get("recognition", {}).get("descriptors", ["sift"])
))
PYEOF
)
# shellcheck disable=SC2086
$PY scripts/extract_features.py --config "$CONFIG" --split trainval $VOCAB_ARGS
# shellcheck disable=SC2086
$PY scripts/extract_features.py --config "$CONFIG" --split test $VOCAB_ARGS

echo "=== 6/8  training (initial SVM + hard-negative mining) ==="
bash scripts/train.sh "$CONFIG" trainval

echo "=== 7/8  detection + VOC evaluation ==="
bash scripts/evaluate.sh "$CONFIG" test

echo "=== 8/8  proposal-count experiment ==="
$PY -m experiments.proposal_count_vs_recall --config "$CONFIG" --split test

echo
echo "PIPELINE COMPLETE."
echo "  metrics : outputs/metrics/"
echo "  runs    : outputs/experiments/"
echo "This is a reproduction PIPELINE; see 'Known limitations' in the README for"
echo "the documented differences from the published systems."
