"""Experiment: the effect of the Selective Search diversification axes.

IJCV 2013, Section 5.1 ablates the three diversification axes -- colour space,
similarity subset, and the segmentation threshold ``k`` -- reporting MABO and the
number of windows for each (their Tables 3 and 4).  This experiment runs the same
ablation with this implementation: each variant generates proposals from scratch
and is scored by ABO/MABO and recall.

Being an ablation over *proposal generation*, it does not need the recognition
pipeline, so it runs on modest hardware.

Usage
-----
    python -m experiments.color_descriptor_ablation --config configs/voc07_smoke.yaml \\
        --axis color_space
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from pathlib import Path as _Path

import numpy as np

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from datasets.voc import VOCDataset  # noqa: E402
from evaluation.proposal_recall import best_overlaps, recall_at_threshold  # noqa: E402
from evaluation.timing import StageTimer  # noqa: E402
from experiments.runtime import RunDirectory  # noqa: E402
from scripts.pipeline_config import load_pipeline_config  # noqa: E402
from selective_search.pipeline import (  # noqa: E402
    SelectiveSearchParameters,
    selective_search_proposals,
)
from selective_search.proposals import parse_similarity_terms  # noqa: E402

#: The axes IJCV 2013 Section 5.1 varies.
AXES = ("color_space", "similarity", "k")

#: Defaults per axis: the paper's own candidate sets where it names them.
AXIS_VALUES: dict[str, tuple[str, ...]] = {
    # IJCV 2013 Sec. 3.2 lists 8 colour spaces; C is not implemented here.
    "color_space": ("rgb", "hsv", "lab", "rgi", "normalized_rgb", "hue", "intensity"),
    # IJCV 2013 Table 3 ablates the similarity measures individually and combined.
    "similarity": ("C", "T", "S", "F", "T+S", "C+T+S+F"),
    # IJCV 2013 Table 4 uses these thresholds.
    "k": ("50", "100", "150", "300"),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/voc07_smoke.yaml"))
    parser.add_argument("--split", default=None)
    parser.add_argument("--axis", choices=AXES, default="color_space")
    parser.add_argument("--values", default=None, help="Comma-separated override")
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--max-images", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    dataset_config = config.get("dataset", {})
    settings = config.get("selective_search", {})
    split = args.split or dataset_config.get("test_split", "test")
    values = (
        [value.strip() for value in args.values.split(",") if value.strip()]
        if args.values
        else list(AXIS_VALUES[args.axis])
    )

    dataset = VOCDataset(dataset_config.get("root", "data/raw/VOCdevkit/VOC2007"), split)
    limit = args.max_images if args.max_images is not None else dataset_config.get("max_images")
    image_ids = dataset.image_ids[:limit] if limit else dataset.image_ids
    images = [dataset.image(image_id) for image_id in image_ids]
    truth = [dataset.annotation(image_id).without_difficult().boxes for image_id in image_ids]

    base_color = settings.get("color_spaces", ["hsv"])[0]
    base_k = float(settings.get("ks", [100.0])[0])
    base_similarity = settings.get("similarities", ["C+T+S+F"])[0]

    timer = StageTimer()
    results: dict[str, dict[str, float]] = {}
    print(f"config : {args.config} ({config['name']})")
    print(f"split  : {split} ({len(image_ids)} images), ablating {args.axis}")
    print()
    print(f"{'value':>16} {'#windows':>10} {'ABO':>8} {'recall@0.5':>11}")

    for value in values:
        color_space, k, similarity = base_color, base_k, base_similarity
        if args.axis == "color_space":
            color_space = value
        elif args.axis == "k":
            k = float(value)
        else:
            similarity = value

        parameters = SelectiveSearchParameters(
            color_space=color_space,
            k=k,
            min_size=int(k),
            sigma=float(settings.get("sigma", 0.8)),
            strategy=parse_similarity_terms(similarity),
        )
        proposals_per_image = []
        with timer(f"{args.axis}={value}"):
            for image in images:
                proposals = selective_search_proposals(
                    image,
                    parameters,
                    seed=int(settings.get("seed", 0)),
                    min_box_size=int(settings.get("min_box_size", 0)),
                )
                proposals_per_image.append(proposals.boxes)

        overlaps = best_overlaps(proposals_per_image, truth)
        entry = {
            "windows_per_image": float(np.mean([p.shape[0] for p in proposals_per_image])),
            "abo": float(overlaps.mean()) if overlaps.size else 0.0,
            "recall_at_0.5": recall_at_threshold(overlaps, 0.5),
        }
        results[str(value)] = entry
        print(
            f"{value:>16} {entry['windows_per_image']:10.1f} {entry['abo']:8.4f} "
            f"{entry['recall_at_0.5']:11.4f}"
        )

    run = RunDirectory(f"ablation_{args.axis}", root=args.output_root)
    run.save_run(
        config,
        {
            "axis": args.axis,
            "values": values,
            "baseline": {"color_space": base_color, "k": base_k, "similarity": base_similarity},
            "results": results,
            "split": split,
            "num_images": len(image_ids),
        },
        seed=settings.get("seed"),
        timer=timer,
    )
    print()
    print("Reference: IJCV 2013 Table 3 (similarity ablation) and Table 4 (full grids).")
    print(f"run: {run.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
