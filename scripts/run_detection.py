"""Apply the trained class models to a split and write ranked detections.

Per test image (Phase 11)::

    cached proposals + cached features -> class scores -> per-class suppression

Output (machine readable, never only a rendering)::

    outputs/detections/<dataset>/<split>/<class>.txt

in the VOC submission format used by the devkit::

    <image_id> <score> <xmin> <ymin> <xmax> <ymax>      (1-based inclusive)

plus ``detections.npz`` per class with the same data in internal coordinates.

Usage
-----
    python scripts/run_detection.py --config configs/voc07_smoke.yaml --split test
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from pathlib import Path as _Path

import numpy as np

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from datasets.splits import VOC_CLASSES  # noqa: E402
from datasets.voc import VOCDataset  # noqa: E402
from detection.bbox import to_voc  # noqa: E402
from detection.detector import detect_class  # noqa: E402
from evaluation.timing import StageTimer  # noqa: E402
from recognition.hik_svm import load_model  # noqa: E402
from scripts.pipeline_config import load_pipeline_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/voc07_smoke.yaml"))
    parser.add_argument("--split", default=None)
    parser.add_argument("--feature-cache", type=Path, default=Path("data/cache/features"))
    parser.add_argument("--models", type=Path, default=Path("checkpoints/svm"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/detections"))
    parser.add_argument("--classes", default=None)
    parser.add_argument("--max-images", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    dataset_config = config.get("dataset", {})
    detection_config = config.get("detection", {})
    split = args.split or dataset_config.get("test_split", "test")
    dataset_name = dataset_config.get("name", "VOC2007")

    dataset = VOCDataset(dataset_config.get("root", "data/raw/VOCdevkit/VOC2007"), split)
    limit = args.max_images if args.max_images is not None else dataset_config.get("max_images")
    image_ids = dataset.image_ids[:limit] if limit else dataset.image_ids
    feature_dir = args.feature_cache / dataset_name / split

    requested = (
        [name.strip() for name in args.classes.split(",") if name.strip()]
        if args.classes
        else config.get("training", {}).get("classes", list(VOC_CLASSES))
    )
    models = {}
    for class_name in requested:
        path = args.models / class_name / "final.npz"
        if path.exists():
            models[class_name] = load_model(path)
    if not models:
        raise SystemExit(
            f"no trained models found under {args.models} for classes {requested}.\n"
            "Run scripts/train_detector.py first."
        )

    destination = args.output_dir / dataset_name / split
    destination.mkdir(parents=True, exist_ok=True)
    overlap = float(detection_config.get("suppression_overlap", 0.30))
    max_proposals = detection_config.get("max_proposals")

    print(f"config    : {args.config} ({config['name']})")
    print(f"split     : {split} ({len(image_ids)} images)")
    print(f"models    : {sorted(models)}")
    print(f"suppression: IoU > {overlap} within each class")
    print(f"proposals : {'all' if max_proposals is None else max_proposals} per image")

    timer = StageTimer()
    per_class: dict[str, list[tuple[str, float, np.ndarray]]] = {name: [] for name in models}
    start = time.perf_counter()

    for position, image_id in enumerate(image_ids, start=1):
        path = feature_dir / f"{image_id}.npz"
        if not path.exists():
            raise SystemExit(f"missing features for {image_id}: {path}")
        with np.load(path, allow_pickle=False) as data:
            is_gt = np.asarray(data["is_ground_truth"], dtype=bool)
            # Ground-truth rows are training material; a detector must never see
            # them at test time.
            features = np.asarray(data["features"])[~is_gt]
            boxes = np.asarray(data["boxes"], dtype=np.int32)[~is_gt]
            priorities = np.asarray(data["priorities"], dtype=np.float64)[~is_gt]
        if features.shape[0] == 0:
            continue

        for class_name, model in models.items():
            with timer("detect"):
                detections = detect_class(
                    features,
                    boxes,
                    model,
                    priorities=priorities,
                    overlap_threshold=overlap,
                    max_proposals=max_proposals,
                )
            for detection in detections:
                per_class[class_name].append((image_id, detection.score, detection.box))
        if position % 25 == 0 or position == len(image_ids):
            print(f"  {position}/{len(image_ids)} images")

    print()
    for class_name, entries in per_class.items():
        entries.sort(key=lambda item: (-item[1], item[0]))
        boxes = (
            np.stack([entry[2] for entry in entries]).astype(np.int32)
            if entries
            else np.zeros((0, 4), dtype=np.int32)
        )
        scores = np.asarray([entry[1] for entry in entries], dtype=np.float64)
        image_ids_array = np.array([entry[0] for entry in entries])
        np.savez_compressed(
            destination / f"{class_name}.npz",
            image_ids=image_ids_array,
            boxes=boxes,
            scores=scores,
        )
        voc_boxes = to_voc(boxes) if boxes.shape[0] else boxes
        with open(destination / f"{class_name}.txt", "w", encoding="utf-8") as handle:
            for (image_id, score, _), voc_box in zip(entries, voc_boxes.tolist()):
                handle.write(
                    f"{image_id} {score:.6f} {voc_box[0]} {voc_box[1]} {voc_box[2]} {voc_box[3]}\n"
                )
        print(f"{class_name:>14}: {len(entries):6d} detections")

    print()
    print(f"detections written to {destination}")
    print(f"elapsed: {time.perf_counter() - start:.1f} s")
    if timer.seconds:
        print(timer.describe())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
