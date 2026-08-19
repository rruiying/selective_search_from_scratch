"""Verify an extracted PASCAL VOC dataset and summarise it.

"Preparation" here is deliberately thin: the raw dataset under ``data/raw/`` is
**immutable** and the dataset API reads it directly (:mod:`datasets.voc`), so
there is no copy step and no re-encoding.  What this script does is check that
the download is complete and usable, report the split statistics so they can be
compared with the devkit's own table, and write a machine-readable summary.

Usage
-----
    python scripts/prepare_voc.py --root data/raw/VOCdevkit/VOC2007
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from datasets.annotations import annotation_path, parse_voc_annotation
from datasets.splits import VOC_CLASSES, VOC_SPLITS, read_split


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("data/raw/VOCdevkit/VOC2007"))
    parser.add_argument(
        "--splits", default="train,val,trainval,test", help="Comma-separated splits to check"
    )
    parser.add_argument("--output", type=Path, default=Path("data/processed/voc2007_summary.json"))
    parser.add_argument(
        "--full-scan",
        action="store_true",
        help="Parse every annotation (slower) instead of only counting images",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    root = args.root
    if not (root / "JPEGImages").exists():
        raise SystemExit(
            f"{root} does not look like a VOC2007 directory (no JPEGImages/).\n"
            "Run: bash scripts/download_voc.sh"
        )

    summary: dict[str, object] = {"root": str(root), "classes": list(VOC_CLASSES), "splits": {}}
    print(f"VOC root: {root}")
    print(f"{'split':>10} {'images':>8} {'objects':>9} {'difficult':>10}")

    for split in [name.strip() for name in args.splits.split(",") if name.strip()]:
        if split not in VOC_SPLITS:
            raise SystemExit(f"unknown split {split!r}; expected one of {VOC_SPLITS}")
        try:
            image_ids = read_split(root, split)
        except FileNotFoundError as error:
            print(f"{split:>10} {'-':>8} {'-':>9} {'-':>10}   ({error})")
            continue

        objects = 0
        difficult = 0
        per_class: Counter[str] = Counter()
        if args.full_scan:
            for image_id in image_ids:
                annotation = parse_voc_annotation(annotation_path(root, image_id), image_id)
                objects += annotation.num_objects
                difficult += int(annotation.difficult.sum())
                per_class.update(annotation.without_difficult().class_names)

        print(
            f"{split:>10} {len(image_ids):8d} "
            f"{objects if args.full_scan else '-':>9} {difficult if args.full_scan else '-':>10}"
        )
        summary["splits"][split] = {  # type: ignore[index]
            "num_images": len(image_ids),
            "num_objects": objects if args.full_scan else None,
            "num_difficult": difficult if args.full_scan else None,
            "objects_per_class": dict(per_class) if args.full_scan else None,
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)

    print()
    print(f"summary written to {args.output}")
    print("Reference (devkit Table 1): 9,963 images and 24,640 annotated objects in total,")
    print("split 50% trainval / 50% test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
