"""Extract and cache per-proposal recognition features for a VOC split.

Per proposal (Phases 7-9)::

    crop -> dense SIFT / OpponentSIFT / RGB-SIFT   (K_i, D_local)
         -> visual words                           (K_i,)
         -> spatial-pyramid histogram              (C * V,)

and the descriptor families are concatenated, giving one fixed-length vector per
proposal.  Ground-truth boxes are encoded too (they are the positive training
examples of Phase 10), which is why ``--include-ground-truth`` defaults on for
training splits.

Cache layout::

    data/cache/features/<dataset>/<split>/<image_id>.npz
        features      (M, D) float32   -- float32 on purpose; see the note below
        boxes         (M, 4) int32
        priorities    (M,)   float64
        is_ground_truth (M,) bool
        gt_labels     (M,)   int32     -- class index for GT rows, -1 otherwise
        gt_difficult  (M,)   bool
        fingerprint   str

Storage
-------
The full paper feature is 360,000-d per proposal (IJCV 2013).  At float32 that is
1.44 MB **per proposal**; a single image with 2,000 proposals would be ~2.9 GB.
This is the dominant practical cost of the historical pipeline and the reason a
real run needs either a small vocabulary, few proposals, or on-the-fly encoding.
The script prints the measured bytes per proposal so the budget is visible before
a long run, and never silently promotes the cache to float64.

Usage
-----
    python scripts/extract_features.py --config configs/voc07_smoke.yaml \\
        --vocabulary checkpoints/vocabularies/smoke_sift.npz
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from pathlib import Path as _Path

import numpy as np

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))

from datasets.voc import VOCDataset  # noqa: E402
from evaluation.timing import StageTimer  # noqa: E402
from experiments.runtime import check_fingerprint, config_fingerprint  # noqa: E402
from recognition.color_sift import extract_proposal_descriptors  # noqa: E402
from recognition.spatial_pyramid import concatenate_families, encode_spatial_bow  # noqa: E402
from recognition.vocabulary import VisualVocabulary, load_vocabulary  # noqa: E402
from scripts.pipeline_config import (  # noqa: E402
    fingerprint_payload,
    load_pipeline_config,
    spatial_pyramid_from_config,
)


def encode_proposal(
    image: np.ndarray,
    box: np.ndarray,
    vocabularies: dict[str, VisualVocabulary],
    pyramid,
    *,
    step: int,
    sigma: float | None = None,
) -> np.ndarray:
    """Encode one proposal window as the concatenated spatial-pyramid feature.

    Returns
    -------
    numpy.ndarray
        Shape ``(sum_f C * V_f,)`` float32.  A crop too small for one SIFT window
        yields an all-zero vector (Phase 7 returns no descriptors, Phase 9 pools
        nothing) -- valid input for the histogram-intersection kernel.
    """
    x1, y1, x2, y2 = (int(value) for value in np.asarray(box).reshape(-1))
    width, height = x2 - x1, y2 - y1
    per_family: dict[str, np.ndarray] = {}
    for family, vocabulary in vocabularies.items():
        local = extract_proposal_descriptors(image, box, family, step=step, sigma=sigma)
        word_ids = vocabulary.assign(local.descriptors)
        per_family[family] = encode_spatial_bow(
            word_ids, local.positions, width, height, vocabulary.size, pyramid
        )
    return concatenate_families(per_family)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=Path("configs/voc07_smoke.yaml"))
    parser.add_argument("--split", default=None)
    parser.add_argument(
        "--vocabulary",
        action="append",
        default=None,
        metavar="PATH",
        help="Vocabulary checkpoint; repeat once per descriptor family",
    )
    parser.add_argument("--proposal-cache", type=Path, default=Path("data/cache/proposals"))
    parser.add_argument("--cache-root", type=Path, default=Path("data/cache/features"))
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--max-proposals", type=int, default=None)
    parser.add_argument("--no-ground-truth", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_pipeline_config(args.config)
    dataset_config = config.get("dataset", {})
    recognition_config = config.get("recognition", {})
    split = args.split or dataset_config.get("train_split", "trainval")
    dataset_name = dataset_config.get("name", "VOC2007")

    if not args.vocabulary:
        raise SystemExit(
            "no vocabulary given. Train one first, e.g.\n"
            "  python -m training.build_vocabulary --image-dir <images> "
            "--descriptor sift --size 32 --output checkpoints/vocabularies/smoke_sift.npz\n"
            "then pass --vocabulary checkpoints/vocabularies/smoke_sift.npz"
        )
    vocabularies: dict[str, VisualVocabulary] = {}
    for path in args.vocabulary:
        vocabulary = load_vocabulary(path)
        vocabularies[vocabulary.descriptor_type] = vocabulary

    pyramid = spatial_pyramid_from_config(config)
    step = int(recognition_config.get("dense_step", 1))
    sigma = recognition_config.get("sigma")
    fingerprint = config_fingerprint(
        {
            **fingerprint_payload(config, "features"),
            "vocabularies": {
                name: [vocabulary.size, vocabulary.descriptor_dim, vocabulary.metadata]
                for name, vocabulary in sorted(vocabularies.items())
            },
        }
    )

    dataset = VOCDataset(dataset_config.get("root", "data/raw/VOCdevkit/VOC2007"), split)
    limit = args.max_images if args.max_images is not None else dataset_config.get("max_images")
    image_ids = dataset.image_ids[:limit] if limit else dataset.image_ids

    proposal_dir = args.proposal_cache / dataset_name / split
    destination = args.cache_root / dataset_name / split
    destination.mkdir(parents=True, exist_ok=True)

    dimension = sum(pyramid.feature_dimension(v.size) for v in vocabularies.values())
    print(f"config       : {args.config} ({config['name']})")
    print(f"split        : {split} ({len(image_ids)} images)")
    print(f"families     : {sorted(vocabularies)}")
    print(f"pyramid      : {pyramid.describe()}")
    print(f"feature dim  : {dimension} = sum_f {pyramid.num_cells} cells x V_f")
    print(f"              ({dimension * 4 / 1e6:.2f} MB per 1,000 proposals at float32)")
    print(f"fingerprint  : {fingerprint}")

    timer = StageTimer()
    computed = reused = 0
    total_proposals = 0
    start = time.perf_counter()

    for position, image_id in enumerate(image_ids, start=1):
        path = destination / f"{image_id}.npz"
        if path.exists() and not args.force:
            with np.load(path, allow_pickle=False) as data:
                check_fingerprint(
                    str(data["fingerprint"]) if "fingerprint" in data else None,
                    fingerprint,
                    path,
                )
                total_proposals += int(data["features"].shape[0])
            reused += 1
            continue

        proposal_path = proposal_dir / f"{image_id}.npz"
        if not proposal_path.exists():
            raise SystemExit(
                f"missing proposals for {image_id}: {proposal_path}\n"
                "Run scripts/generate_proposals.py first."
            )
        with np.load(proposal_path, allow_pickle=False) as data:
            boxes = np.asarray(data["boxes"], dtype=np.int32)
            priorities = np.asarray(data["priorities"], dtype=np.float64)
        if args.max_proposals is not None:
            boxes, priorities = boxes[: args.max_proposals], priorities[: args.max_proposals]

        annotation = dataset.annotation(image_id)
        is_ground_truth = np.zeros(boxes.shape[0], dtype=bool)
        gt_labels = np.full(boxes.shape[0], -1, dtype=np.int32)
        gt_difficult = np.zeros(boxes.shape[0], dtype=bool)
        if not args.no_ground_truth and annotation.num_objects:
            boxes = np.vstack([boxes, annotation.boxes])
            priorities = np.concatenate([priorities, np.zeros(annotation.num_objects)])
            is_ground_truth = np.concatenate(
                [is_ground_truth, np.ones(annotation.num_objects, dtype=bool)]
            )
            gt_labels = np.concatenate([gt_labels, annotation.labels])
            gt_difficult = np.concatenate([gt_difficult, annotation.difficult])

        image = dataset.image(image_id)
        with timer("encode"):
            features = np.stack(
                [
                    encode_proposal(image, box, vocabularies, pyramid, step=step, sigma=sigma)
                    for box in boxes
                ]
            ).astype(np.float32)

        np.savez_compressed(
            path,
            features=features,
            boxes=boxes,
            priorities=priorities,
            is_ground_truth=is_ground_truth,
            gt_labels=gt_labels,
            gt_difficult=gt_difficult,
            fingerprint=np.array(fingerprint),
        )
        total_proposals += features.shape[0]
        computed += 1
        if position % 10 == 0 or position == len(image_ids):
            print(f"  {position}/{len(image_ids)} images, {total_proposals} rows encoded")

    print()
    print(f"computed {computed}, reused {reused}, {total_proposals} feature rows")
    print(f"cache: {destination}")
    print(f"elapsed: {time.perf_counter() - start:.1f} s")
    if timer.seconds:
        print(timer.describe())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
