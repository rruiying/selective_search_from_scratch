"""Train the one-vs-rest HIK SVM detectors from cached features (Phases 10-11).

Per class::

    positives        = ground-truth windows of that class          [Phase 10]
    initial negatives= proposals with 20-50% overlap, de-duplicated
    initial SVM      = histogram-intersection-kernel SVM
    hard negatives   = highest-scoring location of each negative image [Phase 11]
    retrain          = refit from scratch, repeat

Checkpoints go to ``checkpoints/svm/<class>/{initial,round_01,...,final}.npz``.

Usage
-----
    python scripts/train_detector.py --config configs/voc07_smoke.yaml
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from pathlib import Path as _Path

import numpy as np

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from datasets.splits import VOC_CLASSES, class_to_index  # noqa: E402
from datasets.voc import VOCDataset  # noqa: E402
from experiments.runtime import RunDirectory  # noqa: E402
from recognition.hik_svm import spatial_kernel_weights  # noqa: E402
from scripts.pipeline_config import load_pipeline_config, spatial_pyramid_from_config  # noqa: E402
from training.hard_negative_mining import NegativeImage, is_negative_image  # noqa: E402
from training.retrain_svm import train_with_hard_negative_mining  # noqa: E402
from training.sample_training_regions import (  # noqa: E402
    GroundTruthObject,
    select_training_regions,
)


def _load_image_features(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files if key != "fingerprint"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/voc07_smoke.yaml"))
    parser.add_argument("--split", default=None)
    parser.add_argument("--feature-cache", type=Path, default=Path("data/cache/features"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/svm"))
    parser.add_argument("--classes", default=None, help="Comma-separated subset")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--weighted-kernel", action="store_true",
                        help="Weight the kernel by the spatial-pyramid cell weights")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    dataset_config = config.get("dataset", {})
    training_config = config.get("training", {})
    split = args.split or dataset_config.get("train_split", "trainval")
    dataset_name = dataset_config.get("name", "VOC2007")

    dataset = VOCDataset(dataset_config.get("root", "data/raw/VOCdevkit/VOC2007"), split)
    limit = args.max_images if args.max_images is not None else dataset_config.get("max_images")
    image_ids = dataset.image_ids[:limit] if limit else dataset.image_ids
    feature_dir = args.feature_cache / dataset_name / split

    classes = (
        [name.strip() for name in args.classes.split(",") if name.strip()]
        if args.classes
        else training_config.get("classes", list(VOC_CLASSES))
    )

    print(f"config   : {args.config} ({config['name']})")
    print(f"split    : {split} ({len(image_ids)} images)")
    print(f"classes  : {len(classes)} -> {classes[:6]}{' ...' if len(classes) > 6 else ''}")
    print(f"features : {feature_dir}")

    # Load every image's cached features once; the training sets below are
    # index selections into these arrays, never a second encoding pass.
    cache: dict[str, dict[str, np.ndarray]] = {}
    annotations = {}
    for image_id in image_ids:
        path = feature_dir / f"{image_id}.npz"
        if not path.exists():
            raise SystemExit(
                f"missing features for {image_id}: {path}\nRun scripts/extract_features.py first."
            )
        cache[image_id] = _load_image_features(path)
        annotations[image_id] = dataset.annotation(image_id)

    dimension = int(next(iter(cache.values()))["features"].shape[1])
    kernel_weights = None
    if args.weighted_kernel:
        pyramid = spatial_pyramid_from_config(config)
        vocabulary_size = int(config.get("recognition", {}).get("vocabulary_size", 0))
        families = len(config.get("recognition", {}).get("descriptors", ["sift"]))
        kernel_weights = spatial_kernel_weights(pyramid, vocabulary_size, families)
        if kernel_weights.shape[0] != dimension:
            raise SystemExit(
                f"weighted kernel expects {kernel_weights.shape[0]} dimensions but the "
                f"cached features have {dimension}"
            )

    run = RunDirectory("train_detector", root="outputs/experiments")
    summary: dict[str, object] = {"classes": {}, "feature_dimension": dimension}
    rounds = int(training_config.get("hard_negative_rounds", 2))
    started = time.perf_counter()

    print()
    print(f"{'class':>14} {'pos':>5} {'init-neg':>9} {'hard-neg':>9} {'SVs':>6} {'seconds':>9}")
    for class_name in classes:
        class_index = class_to_index(class_name)
        positive_rows: list[np.ndarray] = []
        negative_rows: list[np.ndarray] = []
        negative_images: list[NegativeImage] = []

        for image_id in image_ids:
            entry = cache[image_id]
            annotation = annotations[image_id]
            features = entry["features"]
            boxes = entry["boxes"]
            is_gt = entry["is_ground_truth"].astype(bool)
            objects = [
                GroundTruthObject(box, name, bool(flag), image_id)
                for box, name, flag in zip(
                    annotation.boxes, annotation.class_names, annotation.difficult
                )
            ]

            if is_negative_image(objects, class_name):
                proposal_rows = ~is_gt
                negative_images.append(
                    NegativeImage(image_id, features[proposal_rows], boxes[proposal_rows])
                )
                continue

            # Positives: the ground-truth rows of this class (non-difficult).
            gt_rows = np.flatnonzero(is_gt & (entry["gt_labels"] == class_index)
                                     & ~entry["gt_difficult"].astype(bool))
            positive_rows.extend(features[row] for row in gt_rows)

            # Initial negatives: geometric selection over this image's proposals.
            proposal_index = np.flatnonzero(~is_gt)
            training_set = select_training_regions(
                objects,
                boxes[proposal_index],
                class_name,
                image_id=image_id,
                overlap_low=float(training_config.get("negative_overlap_low", 0.20)),
                overlap_high=float(training_config.get("negative_overlap_high", 0.50)),
                duplicate_overlap=float(training_config.get("negative_duplicate_overlap", 0.70)),
            )
            selected = {tuple(region.box.tolist()) for region in training_set.regions
                        if region.label == -1}
            for row in proposal_index:
                if tuple(boxes[row].tolist()) in selected:
                    negative_rows.append(features[row])

        if not positive_rows or not negative_rows:
            print(f"{class_name:>14} {len(positive_rows):5d} {len(negative_rows):9d}"
                  f"{'  skipped (need both positives and negatives)':>36}")
            summary["classes"][class_name] = {  # type: ignore[index]
                "skipped": True,
                "num_positives": len(positive_rows),
                "num_initial_negatives": len(negative_rows),
            }
            continue

        start = time.perf_counter()
        history = train_with_hard_negative_mining(
            np.stack(positive_rows),
            np.stack(negative_rows),
            negative_images,
            class_name,
            rounds=rounds,
            C=float(training_config.get("C", 1.0)),
            kernel_weights=kernel_weights,
            checkpoint_dir=args.output_dir / class_name,
        )
        elapsed = time.perf_counter() - start
        print(
            f"{class_name:>14} {len(positive_rows):5d} {len(negative_rows):9d} "
            f"{len(history.hard_negatives):9d} {history.final_model.num_support_vectors:6d} "
            f"{elapsed:9.2f}"
        )
        summary["classes"][class_name] = {  # type: ignore[index]
            "num_positives": len(positive_rows),
            "num_initial_negatives": len(negative_rows),
            "num_hard_negatives": len(history.hard_negatives),
            "rounds": [
                {
                    "round": record.round_index,
                    "new_hard_negatives": record.new_hard_negatives,
                    "num_negatives": record.num_negatives,
                    "num_support_vectors": record.num_support_vectors,
                }
                for record in history.rounds
            ],
            "stopped_because": history.stopped_because,
            "seconds": elapsed,
        }

    summary["total_seconds"] = time.perf_counter() - started
    run.save_run(config, summary, seed=int(config.get("selective_search", {}).get("seed", 0)))
    print()
    print(f"checkpoints: {args.output_dir}")
    print(f"run record : {run.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
