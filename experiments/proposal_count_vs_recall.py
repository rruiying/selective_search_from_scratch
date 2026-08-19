"""Experiment: recall as a function of the number of proposals kept.

Selective Search ranks its locations (Phase 6, ``v = RND * i``).  This experiment
asks what that ranking buys: how many of the top-``n`` proposals are needed to
cover the ground-truth objects at a given IoU.

Usage
-----
    python -m experiments.proposal_count_vs_recall --config configs/ijcv2013.yaml --split test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from pathlib import Path as _Path

import numpy as np

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from datasets.voc import VOCDataset  # noqa: E402
from evaluation.proposal_recall import recall_vs_proposal_count  # noqa: E402
from evaluation.timing import StageTimer  # noqa: E402
from experiments.proposal_recall import load_cached_proposals  # noqa: E402
from experiments.runtime import RunDirectory  # noqa: E402
from scripts.pipeline_config import load_pipeline_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/voc07_smoke.yaml"))
    parser.add_argument("--split", default=None)
    parser.add_argument("--proposal-cache", type=Path, default=Path("data/cache/proposals"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments"))
    parser.add_argument(
        "--counts",
        default="10,50,100,500,1000,2000",
        help="Proposal budgets; the papers do not fix a grid, so this is configurable",
    )
    parser.add_argument("--threshold", type=float, default=0.5, help="PASCAL criterion")
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--no-plot", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    dataset_config = config.get("dataset", {})
    split = args.split or dataset_config.get("test_split", "test")
    dataset_name = dataset_config.get("name", "VOC2007")
    counts = [int(value) for value in args.counts.split(",") if value.strip()]

    dataset = VOCDataset(dataset_config.get("root", "data/raw/VOCdevkit/VOC2007"), split)
    limit = args.max_images if args.max_images is not None else dataset_config.get("max_images")
    image_ids = dataset.image_ids[:limit] if limit else dataset.image_ids
    cache_dir = args.proposal_cache / dataset_name / split

    timer = StageTimer()
    with timer("load"):
        proposals = [load_cached_proposals(cache_dir, image_id) for image_id in image_ids]
        truth = [dataset.annotation(image_id).without_difficult().boxes for image_id in image_ids]

    with timer("recall"):
        curve = recall_vs_proposal_count(
            proposals, truth, counts=counts, threshold=args.threshold
        )

    available = float(np.mean([p.shape[0] for p in proposals])) if proposals else 0.0
    print(f"config : {args.config} ({config['name']})")
    print(f"split  : {split} ({len(image_ids)} images)")
    print(f"proposals available per image: {available:.1f}")
    print()
    print(f"{'#proposals':>11} {'recall@%.2f' % args.threshold:>12}")
    for count in counts:
        print(f"{count:11d} {curve[count]:12.4f}")

    run = RunDirectory("proposal_count_vs_recall", root=args.output_root)
    run.save_run(
        config,
        {
            "threshold": args.threshold,
            "counts": counts,
            "recall": {str(count): value for count, value in curve.items()},
            "mean_proposals_available": available,
            "split": split,
            "num_images": len(image_ids),
        },
        seed=config.get("selective_search", {}).get("seed"),
        timer=timer,
    )

    if not args.no_plot:
        try:
            import matplotlib

            matplotlib.use("Agg")
            import matplotlib.pyplot as plt

            figure, axis = plt.subplots(figsize=(5, 3.5))
            axis.plot(counts, [curve[c] for c in counts], marker="o")
            axis.set_xscale("log")
            axis.set_xlabel("number of proposals (top-n of the ranking)")
            axis.set_ylabel(f"recall @ IoU {args.threshold}")
            axis.set_ylim(0.0, 1.02)
            axis.grid(alpha=0.3)
            axis.set_title(f"Proposal count vs recall ({config['name']})")
            figure.tight_layout()
            figure.savefig(run.figure_path("count_vs_recall.png"), dpi=150)
            plt.close(figure)
        except Exception as error:  # pragma: no cover
            print(f"(plot skipped: {error})")

    print()
    print(f"run: {run.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
