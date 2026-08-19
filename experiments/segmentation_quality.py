"""Experiment: how the Felzenszwalb-Huttenlocher scale k affects the initial regions.

Phase 1's ``k`` is Selective Search's "starting regions" diversification axis
(IJCV 2013, Section 3.2).  This experiment reports, per ``k``, the number of
initial regions, their size distribution, and the best overlap those *initial*
regions alone achieve with the ground truth -- i.e. what the grouping starts from.

Usage
-----
    python -m experiments.segmentation_quality --config configs/voc07_smoke.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from pathlib import Path as _Path

import numpy as np

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from datasets.voc import VOCDataset  # noqa: E402
from detection.bbox import boxes_from_bboxes  # noqa: E402
from evaluation.proposal_recall import best_overlaps, recall_at_threshold  # noqa: E402
from evaluation.timing import StageTimer  # noqa: E402
from experiments.runtime import RunDirectory  # noqa: E402
from scripts.pipeline_config import load_pipeline_config  # noqa: E402
from segmentation.felzenszwalb import segment_image  # noqa: E402
from selective_search.color_space import convert_color_space  # noqa: E402
from selective_search.region import build_regions  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/voc07_smoke.yaml"))
    parser.add_argument("--split", default=None)
    parser.add_argument("--ks", default="50,100,150,300", help="IJCV 2013 Table 4 uses these")
    parser.add_argument("--color-space", default="hsv")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--max-images", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    dataset_config = config.get("dataset", {})
    split = args.split or dataset_config.get("train_split", "trainval")
    ks = [float(value) for value in args.ks.split(",") if value.strip()]

    dataset = VOCDataset(dataset_config.get("root", "data/raw/VOCdevkit/VOC2007"), split)
    limit = args.max_images if args.max_images is not None else dataset_config.get("max_images")
    image_ids = dataset.image_ids[:limit] if limit else dataset.image_ids

    timer = StageTimer()
    results: dict[str, dict[str, float]] = {}
    print(f"config : {args.config} ({config['name']})")
    print(f"split  : {split} ({len(image_ids)} images), colour space {args.color_space}")
    print()
    print(f"{'k':>7} {'regions/img':>12} {'median size':>12} {'ABO(init)':>10} {'recall@0.5':>11}")

    for k in ks:
        region_counts: list[int] = []
        sizes: list[int] = []
        proposals_per_image: list[np.ndarray] = []
        truth_per_image: list[np.ndarray] = []

        for image_id in image_ids:
            image = dataset.image(image_id)
            with timer(f"segment_k{k:g}"):
                label_map = segment_image(
                    convert_color_space(image, args.color_space),
                    k=k,
                    min_size=int(k),
                ).label_map
            regions = build_regions(label_map)
            region_counts.append(len(regions))
            sizes.extend(region.size for region in regions.values())
            proposals_per_image.append(
                boxes_from_bboxes(region.bbox for region in regions.values())
            )
            truth_per_image.append(dataset.annotation(image_id).without_difficult().boxes)

        overlaps = best_overlaps(proposals_per_image, truth_per_image)
        entry = {
            "regions_per_image": float(np.mean(region_counts)),
            "median_region_size": float(np.median(sizes)) if sizes else 0.0,
            "abo_initial_regions": float(overlaps.mean()) if overlaps.size else 0.0,
            "recall_at_0.5": recall_at_threshold(overlaps, 0.5),
        }
        results[f"{k:g}"] = entry
        print(
            f"{k:7.0f} {entry['regions_per_image']:12.1f} {entry['median_region_size']:12.0f} "
            f"{entry['abo_initial_regions']:10.4f} {entry['recall_at_0.5']:11.4f}"
        )

    run = RunDirectory("segmentation_quality", root=args.output_root)
    run.save_run(
        config,
        {"color_space": args.color_space, "split": split, "per_k": results},
        seed=config.get("selective_search", {}).get("seed"),
        timer=timer,
    )
    print()
    print("Note: these are the INITIAL regions only -- grouping adds the rest of the hierarchy.")
    print(f"run: {run.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
