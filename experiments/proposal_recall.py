"""Experiment: proposal recall of Selective Search on a VOC split.

Reproduces the central evaluation of the Selective Search papers: how well the
generated locations cover the ground-truth objects.  Reports, from cached
proposals:

* recall at a grid of IoU thresholds (the PASCAL criterion is 0.5);
* Average Best Overlap (ABO) over all objects, and MABO -- the mean over classes
  -- which is the quantity IJCV 2013 Table 4 reports;
* proposals per image.

Usage
-----
    python -m experiments.proposal_recall --config configs/ijcv2013.yaml --split test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from pathlib import Path as _Path

import numpy as np

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from datasets.splits import VOC_CLASSES  # noqa: E402
from datasets.voc import VOCDataset  # noqa: E402
from evaluation.proposal_recall import (  # noqa: E402
    DEFAULT_IOU_THRESHOLDS,
    best_overlaps,
    recall_vs_threshold,
)
from evaluation.timing import StageTimer  # noqa: E402
from experiments.runtime import RunDirectory  # noqa: E402
from scripts.pipeline_config import load_pipeline_config  # noqa: E402


def load_cached_proposals(cache_dir: Path, image_id: str) -> np.ndarray:
    """Load one image's cached proposal boxes, in ranked order."""
    path = cache_dir / f"{image_id}.npz"
    if not path.exists():
        raise SystemExit(
            f"missing proposals for {image_id}: {path}\nRun scripts/generate_proposals.py first."
        )
    with np.load(path, allow_pickle=False) as data:
        return np.asarray(data["boxes"], dtype=np.int32)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/voc07_smoke.yaml"))
    parser.add_argument("--split", default=None)
    parser.add_argument("--proposal-cache", type=Path, default=Path("data/cache/proposals"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--no-plot", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    dataset_config = config.get("dataset", {})
    split = args.split or dataset_config.get("test_split", "test")
    dataset_name = dataset_config.get("name", "VOC2007")

    dataset = VOCDataset(dataset_config.get("root", "data/raw/VOCdevkit/VOC2007"), split)
    limit = args.max_images if args.max_images is not None else dataset_config.get("max_images")
    image_ids = dataset.image_ids[:limit] if limit else dataset.image_ids
    cache_dir = args.proposal_cache / dataset_name / split

    timer = StageTimer()
    proposals_per_image: list[np.ndarray] = []
    truth_per_image: list[np.ndarray] = []
    truth_by_class: dict[str, list[np.ndarray]] = {name: [] for name in VOC_CLASSES}
    proposals_by_class: dict[str, list[np.ndarray]] = {name: [] for name in VOC_CLASSES}

    with timer("load"):
        for image_id in image_ids:
            boxes = load_cached_proposals(cache_dir, image_id)
            annotation = dataset.annotation(image_id).without_difficult()
            proposals_per_image.append(boxes)
            truth_per_image.append(annotation.boxes)
            for class_name in set(annotation.class_names):
                class_boxes = annotation.for_class(class_name).boxes
                truth_by_class[class_name].append(class_boxes)
                proposals_by_class[class_name].append(boxes)

    with timer("recall"):
        result = recall_vs_threshold(
            proposals_per_image, truth_per_image, thresholds=DEFAULT_IOU_THRESHOLDS
        )
        per_class_abo: dict[str, float] = {}
        for class_name in VOC_CLASSES:
            if not truth_by_class[class_name]:
                continue
            overlaps = best_overlaps(proposals_by_class[class_name], truth_by_class[class_name])
            per_class_abo[class_name] = float(overlaps.mean()) if overlaps.size else 0.0

    mabo = float(np.mean(list(per_class_abo.values()))) if per_class_abo else 0.0

    print(f"config : {args.config} ({config['name']})")
    print(f"split  : {split} ({len(image_ids)} images, {result.num_objects} objects)")
    print(f"proposals per image: {result.mean_proposals:.1f}")
    print()
    print(f"{'IoU':>6} {'recall':>9}")
    for threshold, value in sorted(result.recall.items()):
        print(f"{threshold:6.2f} {value:9.4f}")
    print()
    print(f"ABO  (all objects) : {result.average_best_overlap:.4f}")
    print(f"MABO (over {len(per_class_abo):2d} classes): {mabo:.4f}")

    run = RunDirectory("proposal_recall", root=args.output_root)
    metrics = {
        **result.to_dict(),
        "mabo": mabo,
        "abo_per_class": per_class_abo,
        "split": split,
        "num_images": len(image_ids),
    }
    run.save_run(config, metrics, seed=config.get("selective_search", {}).get("seed"), timer=timer)

    if not args.no_plot and result.num_objects:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            thresholds = sorted(result.recall)
            figure, axis = plt.subplots(figsize=(5, 3.5))
            axis.plot(thresholds, [result.recall[t] for t in thresholds], marker="o")
            axis.set_xlabel("IoU threshold")
            axis.set_ylabel("recall")
            axis.set_ylim(0.0, 1.02)
            axis.grid(alpha=0.3)
            axis.set_title(f"Proposal recall ({config['name']}, {split})")
            figure.tight_layout()
            figure.savefig(run.figure_path("recall_vs_iou.png"), dpi=150)
            plt.close(figure)
        except Exception as error:  # pragma: no cover - plotting is optional
            print(f"(plot skipped: {error})")

    print()
    print(f"run: {run.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
