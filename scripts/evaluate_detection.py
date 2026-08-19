"""Evaluate stored detections with the PASCAL VOC protocol and write metrics.

Implements the devkit's rules through :mod:`evaluation.detection_eval`:
IoU >= 0.5, one ground-truth object matched at most once, extra detections of the
same object are false positives, difficult objects ignored, and the VOC 2007
11-point interpolated AP.

Output::

    outputs/metrics/<dataset>_<split>_detection.json

with the per-class APs, the mAP, and enough metadata (config fingerprint, git
commit, environment, seed) to identify the run that produced them.

Usage
-----
    python scripts/evaluate_detection.py --config configs/voc07_smoke.yaml --split test
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from pathlib import Path as _Path

import numpy as np

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from datasets.splits import VOC_CLASSES  # noqa: E402
from datasets.voc import VOCDataset  # noqa: E402
from evaluation.detection_eval import (  # noqa: E402
    ImageDetections,
    ImageGroundTruth,
    evaluate_detections,
)
from experiments.runtime import run_metadata  # noqa: E402
from scripts.pipeline_config import load_pipeline_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/voc07_smoke.yaml"))
    parser.add_argument("--split", default=None)
    parser.add_argument("--detections", type=Path, default=Path("outputs/detections"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--classes", default=None)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--mode", default=None, choices=("voc2007", "area"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    dataset_config = config.get("dataset", {})
    split = args.split or dataset_config.get("test_split", "test")
    dataset_name = dataset_config.get("name", "VOC2007")
    mode = args.mode or config.get("detection", {}).get("metric", "voc2007")

    dataset = VOCDataset(dataset_config.get("root", "data/raw/VOCdevkit/VOC2007"), split)
    limit = args.max_images if args.max_images is not None else dataset_config.get("max_images")
    image_ids = dataset.image_ids[:limit] if limit else dataset.image_ids

    requested = (
        [name.strip() for name in args.classes.split(",") if name.strip()]
        if args.classes
        else config.get("training", {}).get("classes", list(VOC_CLASSES))
    )
    detection_dir = args.detections / dataset_name / split

    annotations = {image_id: dataset.annotation(image_id) for image_id in image_ids}
    evaluated = set(image_ids)

    detections_per_class: dict[str, list[ImageDetections]] = {}
    ground_truth_per_class: dict[str, list[ImageGroundTruth]] = {}
    for class_name in requested:
        ground_truth_per_class[class_name] = [
            ImageGroundTruth(
                image_id,
                annotations[image_id].for_class(class_name).boxes,
                annotations[image_id].for_class(class_name).difficult,
            )
            for image_id in image_ids
        ]
        path = detection_dir / f"{class_name}.npz"
        if not path.exists():
            detections_per_class[class_name] = []
            continue
        with np.load(path, allow_pickle=False) as data:
            image_ids_array = [str(value) for value in data["image_ids"].tolist()]
            boxes = np.asarray(data["boxes"], dtype=np.int32)
            scores = np.asarray(data["scores"], dtype=np.float64)
        grouped: dict[str, list[int]] = {}
        for row, image_id in enumerate(image_ids_array):
            if image_id in evaluated:
                grouped.setdefault(image_id, []).append(row)
        detections_per_class[class_name] = [
            ImageDetections(image_id, boxes[rows], scores[rows])
            for image_id, rows in grouped.items()
        ]

    evaluation = evaluate_detections(
        detections_per_class, ground_truth_per_class, class_names=requested, mode=mode
    )

    print(f"config : {args.config} ({config['name']})")
    print(f"split  : {split} ({len(image_ids)} images)")
    print(f"metric : VOC AP ({mode})")
    print()
    print(evaluation.describe())

    output = args.output or Path("outputs/metrics") / f"{dataset_name}_{split}_detection.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "results": evaluation.to_dict(),
        "config_name": config.get("name"),
        "config_path": str(args.config),
        "dataset": dataset_name,
        "split": split,
        "num_images": len(image_ids),
        "metadata": run_metadata(config, seed=config.get("selective_search", {}).get("seed")),
    }
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    print()
    print(f"metrics written to {output}")
    if config.get("name") == "voc07_smoke":
        print("NOTE: smoke configuration -- these numbers are NOT a paper reproduction.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
