"""Generate and cache Selective Search proposals for a VOC split.

Pipeline per image (Phases 1-6, wired by :mod:`selective_search.pipeline`)::

    image -> segmentation -> regions + RAG -> descriptors -> grouping -> proposals

Cache layout::

    data/cache/proposals/<dataset>/<split>/<image_id>.npz
        boxes         (M, 4) int32   internal [x1, y1, x2, y2)
        priorities    (M,)   float64 Selective Search ranking key, lower = better
        region_ids    (M,)   int64
        strategy_ids  (M,)   str     which grouping run produced each proposal
        hierarchy_positions (M,) int64
        fingerprint   str            config fingerprint (see experiments.runtime)
        num_strategies int

An existing file is reused unless its fingerprint differs (then the run stops
with an explanatory error) or ``--force`` is given.

Usage
-----
    python scripts/generate_proposals.py --config configs/voc07_smoke.yaml
    python scripts/generate_proposals.py --config configs/ijcv2013.yaml --split test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path as _Path

# Allow `python scripts/<name>.py` as well as `python -m scripts.<name>`.
sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))
import time
from pathlib import Path

import numpy as np

from datasets.voc import VOCDataset
from evaluation.timing import StageTimer
from experiments.runtime import check_fingerprint, config_fingerprint
from scripts.pipeline_config import fingerprint_payload, load_pipeline_config, strategy_grid
from selective_search.pipeline import selective_search_diversified


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/voc07_smoke.yaml"))
    parser.add_argument("--split", default=None, help="Override the config's split")
    parser.add_argument("--cache-root", type=Path, default=Path("data/cache/proposals"))
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--force", action="store_true", help="Recompute existing cache entries")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    dataset_config = config.get("dataset", {})
    split = args.split or dataset_config.get("train_split", "trainval")
    grid = strategy_grid(config)
    fingerprint = config_fingerprint(fingerprint_payload(config, "proposals"))

    limit = args.max_images if args.max_images is not None else dataset_config.get("max_images")
    dataset = VOCDataset(dataset_config.get("root", "data/raw/VOCdevkit/VOC2007"), split)
    image_ids = dataset.image_ids[:limit] if limit else dataset.image_ids

    destination = args.cache_root / dataset_config.get("name", "VOC2007") / split
    destination.mkdir(parents=True, exist_ok=True)

    print(f"config       : {args.config} ({config['name']})")
    print(f"split        : {split} ({len(image_ids)} images)")
    print(f"strategies   : {len(grid)} -> {[s.identifier for s in grid][:4]}"
          f"{' ...' if len(grid) > 4 else ''}")
    print(f"fingerprint  : {fingerprint}")
    print(f"cache        : {destination}")

    settings = config.get("selective_search", {})
    timer = StageTimer()
    computed = 0
    reused = 0
    counts: list[int] = []

    start = time.perf_counter()
    for position, image_id in enumerate(image_ids, start=1):
        path = destination / f"{image_id}.npz"
        if path.exists() and not args.force:
            with np.load(path, allow_pickle=False) as data:
                cached = str(data["fingerprint"]) if "fingerprint" in data else None
                check_fingerprint(cached, fingerprint, path)
                counts.append(int(data["boxes"].shape[0]))
            reused += 1
            continue

        image = dataset.image(image_id)
        with timer("selective_search"):
            proposals = selective_search_diversified(
                image,
                grid,
                seed=int(settings.get("seed", 0)),
                min_box_size=int(settings.get("min_box_size", 0)),
            )
        np.savez_compressed(
            path,
            boxes=proposals.boxes,
            priorities=proposals.priorities,
            region_ids=proposals.region_ids,
            hierarchy_positions=proposals.hierarchy_positions,
            strategy_ids=np.array(proposals.strategy_ids),
            fingerprint=np.array(fingerprint),
            num_strategies=np.array(len(grid)),
        )
        counts.append(len(proposals))
        computed += 1
        if position % 25 == 0 or position == len(image_ids):
            print(f"  {position}/{len(image_ids)} images, {np.mean(counts):.0f} proposals/image")

    print()
    print(f"computed {computed}, reused {reused}")
    if counts:
        print(f"proposals per image: mean {np.mean(counts):.1f} min {min(counts)} max {max(counts)}")
    print(f"elapsed: {time.perf_counter() - start:.1f} s")
    if timer.seconds:
        print(timer.describe())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
