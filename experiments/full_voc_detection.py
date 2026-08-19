"""Experiment: the complete VOC 2007 detection run, end to end.

Chains every stage in dependency order and writes one run directory holding the
configuration, the per-class APs, the mAP, the stage timings and the environment.
Each stage is the ordinary script, so this adds orchestration, not a second
implementation.

    proposals (trainval + test)
      -> vocabulary(ies)
      -> features (trainval + test)
      -> initial SVM + hard-negative mining
      -> detection on test
      -> VOC AP / mAP

**Cost.** With the paper configuration this is a multi-day, multi-hundred-gigabyte
run: ~9,963 images, up to 80 Selective Search strategies, dense SIFT at every
pixel, and a 360,000-d feature per proposal.  Use ``--config
configs/voc07_smoke.yaml`` (seconds, synthetic-scale) to verify the plumbing
first, and read the storage note in ``scripts/extract_features.py``.

Usage
-----
    python -m experiments.full_voc_detection --config configs/iccv2011.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from pathlib import Path as _Path

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from evaluation.timing import StageTimer  # noqa: E402
from experiments.runtime import RunDirectory  # noqa: E402
from scripts.pipeline_config import load_pipeline_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/iccv2011.yaml"))
    parser.add_argument("--proposal-cache", type=Path, default=Path("data/cache/proposals"))
    parser.add_argument("--feature-cache", type=Path, default=Path("data/cache/features"))
    parser.add_argument("--vocabulary", action="append", default=None)
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints/svm"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument(
        "--skip-proposals", action="store_true", help="Reuse an existing proposal cache"
    )
    parser.add_argument(
        "--skip-features", action="store_true", help="Reuse an existing feature cache"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    dataset_config = config.get("dataset", {})
    train_split = dataset_config.get("train_split", "trainval")
    test_split = dataset_config.get("test_split", "test")

    if not args.vocabulary:
        raise SystemExit(
            "--vocabulary is required (one per descriptor family). Build them with\n"
            "  python -m training.build_vocabulary --image-dir <VOC>/JPEGImages \\\n"
            "      --descriptor sift --size 4096 --output checkpoints/vocabularies/sift.npz"
        )

    from scripts import (  # noqa: E402
        evaluate_detection,
        extract_features,
        generate_proposals,
        run_detection,
        train_detector,
    )

    run = RunDirectory("full_voc_detection", root=args.output_root)
    timer = StageTimer()
    limit = ["--max-images", str(args.max_images)] if args.max_images else []

    print(f"=== full VOC detection run: {config['name']} ===")
    print(f"run directory: {run.path}")

    if not args.skip_proposals:
        for split in (train_split, test_split):
            with timer(f"proposals_{split}"):
                generate_proposals.main(
                    ["--config", str(args.config), "--split", split,
                     "--cache-root", str(args.proposal_cache)] + limit
                )

    if not args.skip_features:
        for split in (train_split, test_split):
            vocabulary_arguments: list[str] = []
            for path in args.vocabulary:
                vocabulary_arguments += ["--vocabulary", str(path)]
            with timer(f"features_{split}"):
                extract_features.main(
                    ["--config", str(args.config), "--split", split,
                     "--proposal-cache", str(args.proposal_cache),
                     "--cache-root", str(args.feature_cache)] + vocabulary_arguments + limit
                )

    with timer("train"):
        train_detector.main(
            ["--config", str(args.config), "--split", train_split,
             "--feature-cache", str(args.feature_cache),
             "--output-dir", str(args.checkpoints)] + limit
        )

    detections = run.path / "detections"
    with timer("detect"):
        run_detection.main(
            ["--config", str(args.config), "--split", test_split,
             "--feature-cache", str(args.feature_cache),
             "--models", str(args.checkpoints), "--output-dir", str(detections)] + limit
        )

    metrics_path = run.path / "detection_metrics.json"
    with timer("evaluate"):
        evaluate_detection.main(
            ["--config", str(args.config), "--split", test_split,
             "--detections", str(detections), "--output", str(metrics_path)] + limit
        )

    with open(metrics_path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)

    run.save_run(
        config,
        {
            "mAP": payload["results"]["mAP"],
            "per_class": payload["results"]["per_class"],
            "metric": payload["results"]["metric"],
            "train_split": train_split,
            "test_split": test_split,
        },
        seed=config.get("selective_search", {}).get("seed"),
        timer=timer,
    )
    print()
    print(timer.describe())
    print(f"mAP: {payload['results']['mAP']:.4f}")
    print(f"run: {run.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
