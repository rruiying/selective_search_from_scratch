#!/usr/bin/env bash
# Download and extract the PASCAL VOC 2007 dataset.
#
# Idempotent: existing, complete archives and extractions are left alone. The
# raw dataset under data/raw/ is never modified in place -- every derived
# artifact goes to data/cache/ or data/processed/.
#
# Usage:
#   bash scripts/download_voc.sh                 # trainval + test + devkit
#   bash scripts/download_voc.sh --force         # re-download even if present
#   VOC_ROOT=/data/voc bash scripts/download_voc.sh
#
# Source of the archives: the official PASCAL VOC 2007 pages at
# host.robots.ox.ac.uk (see the README's References section).
set -euo pipefail

VOC_ROOT="${VOC_ROOT:-data/raw}"
BASE_URL="http://host.robots.ox.ac.uk/pascal/VOC/voc2007"
FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

ARCHIVES=(
  "VOCtrainval_06-Nov-2007.tar"
  "VOCtest_06-Nov-2007.tar"
  "VOCdevkit_08-Jun-2007.tar"
)

command -v curl >/dev/null 2>&1 || { echo "error: curl is required" >&2; exit 1; }
command -v tar  >/dev/null 2>&1 || { echo "error: tar is required"  >&2; exit 1; }

mkdir -p "$VOC_ROOT"
echo "VOC root: $VOC_ROOT"

for archive in "${ARCHIVES[@]}"; do
  target="$VOC_ROOT/$archive"
  if [ -s "$target" ] && [ "$FORCE" -eq 0 ]; then
    echo "  [skip]     $archive already downloaded"
  else
    echo "  [download] $archive"
    curl --fail --location --retry 3 --continue-at - \
      --output "$target" "$BASE_URL/$archive" \
      || { echo "error: failed to download $archive from $BASE_URL" >&2; exit 1; }
  fi
done

# Extraction is skipped when the expected directory already exists, so re-running
# never clobbers a dataset a user may have edited or symlinked.
if [ -d "$VOC_ROOT/VOCdevkit/VOC2007/JPEGImages" ] && [ "$FORCE" -eq 0 ]; then
  echo "  [skip]     already extracted to $VOC_ROOT/VOCdevkit/VOC2007"
else
  for archive in "${ARCHIVES[@]}"; do
    echo "  [extract]  $archive"
    tar -xf "$VOC_ROOT/$archive" -C "$VOC_ROOT"
  done
fi

VOC2007="$VOC_ROOT/VOCdevkit/VOC2007"
for required in Annotations JPEGImages ImageSets/Main; do
  [ -d "$VOC2007/$required" ] || { echo "error: $VOC2007/$required missing after extraction" >&2; exit 1; }
done

echo
echo "VOC2007 ready at $VOC2007"
echo "  images:      $(find "$VOC2007/JPEGImages" -name '*.jpg' | wc -l)"
echo "  annotations: $(find "$VOC2007/Annotations" -name '*.xml' | wc -l)"
echo "  (the official dataset has 9,963 images and 24,640 annotated objects)"
echo
echo "Next: python scripts/prepare_voc.py --root $VOC2007"
