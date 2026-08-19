"""Experiment: what hard-negative mining buys (ICCV 2011 / IJCV 2013, Section 4).

The papers introduce mining with "As our initial training set already yields good
models, our models converge in only two iterations".  This experiment measures
that claim on this implementation: train with 0, 1, 2, ... mining rounds and
evaluate detection AP after each, from cached features.

Usage
-----
    python -m experiments.hard_negative_ablation --config configs/voc07_smoke.yaml \\
        --rounds 0,1,2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from pathlib import Path as _Path


sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from datasets.splits import VOC_CLASSES  # noqa: E402
from evaluation.timing import StageTimer  # noqa: E402
from experiments.runtime import RunDirectory  # noqa: E402
from scripts.pipeline_config import load_pipeline_config  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/voc07_smoke.yaml"))
    parser.add_argument("--rounds", default="0,1,2")
    parser.add_argument("--feature-cache", type=Path, default=Path("data/cache/features"))
    parser.add_argument("--output-root", type=Path, default=Path("outputs/experiments"))
    parser.add_argument("--classes", default=None)
    parser.add_argument("--max-images", type=int, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    rounds_list = [int(value) for value in args.rounds.split(",") if value.strip()]
    classes = (
        [name.strip() for name in args.classes.split(",") if name.strip()]
        if args.classes
        else config.get("training", {}).get("classes", list(VOC_CLASSES))
    )

    # The ablation reuses the ordinary training and evaluation entry points so the
    # thing being measured is the pipeline, not a parallel implementation of it.
    from scripts import evaluate_detection, run_detection, train_detector

    timer = StageTimer()
    results: dict[str, object] = {}
    run = RunDirectory("hard_negative_ablation", root=args.output_root)

    print(f"config : {args.config} ({config['name']})")
    print(f"rounds : {rounds_list}")
    print()

    for rounds in rounds_list:
        variant_config = dict(config)
        variant_config["training"] = {**config.get("training", {}), "hard_negative_rounds": rounds}
        variant_path = run.path / f"config_rounds_{rounds}.yaml"
        import yaml

        with open(variant_path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(variant_config, handle, sort_keys=False)

        checkpoints = run.path / f"svm_rounds_{rounds}"
        detections = run.path / f"detections_rounds_{rounds}"
        metrics_path = run.path / f"metrics_rounds_{rounds}.json"

        with timer(f"train_rounds_{rounds}"):
            train_detector.main(
                [
                    "--config", str(variant_path),
                    "--feature-cache", str(args.feature_cache),
                    "--output-dir", str(checkpoints),
                    "--classes", ",".join(classes),
                ]
                + (["--max-images", str(args.max_images)] if args.max_images else [])
            )
        with timer(f"detect_rounds_{rounds}"):
            run_detection.main(
                [
                    "--config", str(variant_path),
                    "--feature-cache", str(args.feature_cache),
                    "--models", str(checkpoints),
                    "--output-dir", str(detections),
                    "--classes", ",".join(classes),
                ]
                + (["--max-images", str(args.max_images)] if args.max_images else [])
            )
        with timer(f"evaluate_rounds_{rounds}"):
            evaluate_detection.main(
                [
                    "--config", str(variant_path),
                    "--detections", str(detections),
                    "--output", str(metrics_path),
                    "--classes", ",".join(classes),
                ]
                + (["--max-images", str(args.max_images)] if args.max_images else [])
            )

        import json

        with open(metrics_path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
        results[str(rounds)] = {
            "mAP": payload["results"]["mAP"],
            "per_class": {
                name: entry["ap"] for name, entry in payload["results"]["per_class"].items()
            },
        }

    print()
    print(f"{'rounds':>8} {'mAP':>8}")
    for rounds in rounds_list:
        print(f"{rounds:8d} {results[str(rounds)]['mAP']:8.4f}")  # type: ignore[index]

    run.save_run(config, {"rounds": rounds_list, "results": results}, timer=timer)
    baseline = results[str(rounds_list[0])]["mAP"]  # type: ignore[index]
    final = results[str(rounds_list[-1])]["mAP"]  # type: ignore[index]
    print()
    print(f"mAP change from {rounds_list[0]} to {rounds_list[-1]} rounds: {final - baseline:+.4f}")
    print(f"run: {run.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
