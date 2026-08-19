"""Build a visual vocabulary (Phase 8) and write it to a checkpoint.

Protocol
--------
Follows van de Sande, Gevers & Snoek, TPAMI 2010, Section IV -- the software used
by van de Sande et al., ICCV 2011, Section 4::

    training images / cached descriptors
      -> sample 200,000 descriptors at random     (paper's protocol)
      -> k-means with V words                     (4,096 in ICCV 2011)
      -> checkpoints/vocabularies/<name>.npz

One vocabulary per descriptor type; SIFT (128-d) and the colour SIFTs (384-d)
cannot share one.

Descriptor sources
------------------
The core vocabulary code consumes *any* iterable of ``(K_i, D)`` arrays, so this
script only has to produce such an iterable.  Two sources are supported:

* ``--descriptor-dir`` -- a directory of cached ``.npy`` / ``.npz`` descriptor
  blocks, streamed one file at a time (the future output of
  ``scripts/extract_features.py``, which is not implemented yet);
* ``--image-dir`` -- a directory of images, from which Phase 7 descriptors are
  extracted on the fly.

IMPLEMENTATION NOTE:
    This deliberately does **not** reach into VOC XML or the dataset layer.  The
    dataset pipeline (``datasets/``) and the descriptor cache
    (``scripts/extract_features.py``) are still empty stubs; wiring vocabulary
    training to either of them now would couple this phase to code that does not
    exist.  When the cache arrives, ``--descriptor-dir`` already consumes it.

Examples
--------
    python -m training.build_vocabulary --image-dir data/raw/images \\
        --descriptor sift --size 256 --output checkpoints/vocabularies/sift.npz

    python -m training.build_vocabulary --config configs/train_voc07.yaml \\
        --descriptor-dir data/cache/features/sift --descriptor sift
"""

from __future__ import annotations

import argparse
import logging
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from recognition.color_sift import DESCRIPTOR_TYPES, extract_descriptors
from recognition.vocabulary import (
    CLUSTERING_METHODS,
    ICCV2011_VOCABULARY_SIZE,
    VOCABULARY_SAMPLE_SIZE,
    build_vocabulary,
    iter_descriptor_files,
    sample_descriptors,
    save_vocabulary,
)

__all__ = ["iter_image_descriptors", "main"]

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".ppm", ".bmp")
DESCRIPTOR_SUFFIXES = (".npy", ".npz")


def _load_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def iter_image_descriptors(
    image_paths: list[Path],
    descriptor_type: str,
    *,
    step: int,
    support_size: int,
    sigma: float | None = None,
) -> Iterator[np.ndarray]:
    """Yield one ``(K_i, D)`` descriptor block per image, loading images lazily.

    Parameters
    ----------
    image_paths : list of Path
        Images to extract from, in a deterministic order.
    descriptor_type : str
        One of :data:`recognition.color_sift.DESCRIPTOR_TYPES`.
    step, support_size, sigma
        Passed to :func:`recognition.color_sift.extract_descriptors`.

    Yields
    ------
    numpy.ndarray
        Shape ``(K_i, D)``, float32.
    """
    from PIL import Image

    for image_path in image_paths:
        with Image.open(image_path) as handle:
            image = np.asarray(handle.convert("RGB"), dtype=np.uint8)
        result = extract_descriptors(
            image,
            descriptor_type,
            step=step,
            support_size=support_size,
            sigma=sigma,
        )
        logger.debug(
            "[build_vocabulary] %s -> %d descriptors", image_path.name, result.num_descriptors
        )
        yield result.descriptors


def _collect_paths(directory: Path, suffixes: tuple[str, ...]) -> list[Path]:
    paths = sorted(
        path for path in directory.rglob("*") if path.suffix.lower() in suffixes
    )
    if not paths:
        raise SystemExit(f"no files with suffixes {suffixes} found under {directory}")
    return paths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--image-dir", type=Path, help="Extract Phase 7 descriptors from these images"
    )
    source.add_argument(
        "--descriptor-dir", type=Path, help="Stream cached .npy/.npz descriptor blocks"
    )
    parser.add_argument("--config", type=Path, default=None, help="YAML config for defaults")
    parser.add_argument(
        "--descriptor", choices=DESCRIPTOR_TYPES, default="sift", help="Descriptor type"
    )
    parser.add_argument("--size", type=int, default=None, help="Vocabulary size V")
    parser.add_argument(
        "--max-descriptors",
        type=int,
        default=None,
        help=f"Training descriptors to sample (paper: {VOCABULARY_SAMPLE_SIZE})",
    )
    parser.add_argument("--max-per-image", type=int, default=None, help="Per-image sample cap")
    parser.add_argument("--method", choices=CLUSTERING_METHODS, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--step", type=int, default=None, help="Dense sampling stride")
    parser.add_argument("--output", type=Path, default=None, help="Checkpoint path (.npz)")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s"
    )

    config = _load_config(args.config)
    recognition_config = _load_config(Path("configs/recognition.yaml"))
    dense_config = recognition_config.get("dense_sift", {})
    vocabulary_config = {
        **recognition_config.get("vocabulary", {}),
        **config.get("vocabulary", {}),
    }

    size = args.size if args.size is not None else int(
        vocabulary_config.get("size", ICCV2011_VOCABULARY_SIZE)
    )
    max_descriptors = args.max_descriptors if args.max_descriptors is not None else int(
        vocabulary_config.get("max_descriptors", VOCABULARY_SAMPLE_SIZE)
    )
    method = args.method or str(vocabulary_config.get("method", "kmeans"))
    seed = args.seed if args.seed is not None else int(vocabulary_config.get("seed", 0))
    step = args.step if args.step is not None else int(dense_config.get("step", 1))
    support_size = int(dense_config.get("support_size", 16))
    sigma = dense_config.get("sigma")
    output = args.output or Path(
        vocabulary_config.get("output", f"checkpoints/vocabularies/{args.descriptor}.npz")
    )

    if args.image_dir is not None:
        paths = _collect_paths(args.image_dir, IMAGE_SUFFIXES)
        sources: Iterator[np.ndarray] = iter_image_descriptors(
            paths, args.descriptor, step=step, support_size=support_size, sigma=sigma
        )
        source_description = f"{len(paths)} images from {args.image_dir}"
    else:
        paths = _collect_paths(args.descriptor_dir, DESCRIPTOR_SUFFIXES)
        sources = iter_descriptor_files(paths)
        source_description = f"{len(paths)} cached descriptor files from {args.descriptor_dir}"

    print("=== Configuration ===")
    print(f"descriptor type   : {args.descriptor}")
    print(f"source            : {source_description}")
    print(f"vocabulary size   : {size}")
    print(f"sampled training  : {max_descriptors} descriptors (paper: {VOCABULARY_SAMPLE_SIZE})")
    print(f"clustering        : {method} (seed {seed})")
    if args.image_dir is not None:
        print(f"dense sampling    : step={step} support={support_size}")

    start = time.perf_counter()
    training_descriptors = sample_descriptors(
        sources,
        max_descriptors=max_descriptors,
        max_per_source=args.max_per_image,
        seed=seed,
    )
    sample_seconds = time.perf_counter() - start
    if training_descriptors.shape[0] < size:
        raise SystemExit(
            f"only {training_descriptors.shape[0]} descriptors sampled but {size} "
            "visual words requested; use more images or a smaller --size"
        )

    start = time.perf_counter()
    vocabulary = build_vocabulary(
        training_descriptors,
        size=size,
        descriptor_type=args.descriptor,
        method=method,
        seed=seed,
    )
    cluster_seconds = time.perf_counter() - start
    path = save_vocabulary(vocabulary, output)

    print()
    print("=== Result ===")
    print(f"training descriptors: {training_descriptors.shape}")
    print(f"centers             : {vocabulary.centers.shape} {vocabulary.centers.dtype}")
    print(f"descriptor type     : {vocabulary.descriptor_type}")
    print(f"metric              : {vocabulary.metric}")
    print(f"checkpoint          : {path}")
    print()
    print("=== Timing (s) ===")
    print(f"{'sampling':<20}: {sample_seconds:.3f}")
    print(f"{'clustering':<20}: {cluster_seconds:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
