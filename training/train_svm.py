"""Train the initial one-vs-rest HIK SVMs (Phase 10) from cached features.

Protocol
--------
van de Sande et al., ICCV 2011, Section 4::

    positives          = all ground-truth object windows of the class
    initial negatives  = selective search locations with 20-50% overlap with a
                         positive, minus near-duplicates (>70% with another
                         negative)
    classifier         = SVM with a histogram intersection kernel, one per class

The *selection* of those windows is :mod:`training.sample_training_regions`; this
script only turns an already-extracted feature/label bundle into trained models.
Hard-negative mining and retraining are Phase 11 and are **not** performed here --
this produces the "initial classification models" the paper describes.

Input bundle
------------
A single ``.npz`` holding

    features     (N, D) float32, non-negative spatial-pyramid histograms
    labels       (N, K) int, +1 / -1 per class
    class_names  (K,)   str

IMPLEMENTATION NOTE:
    The script deliberately consumes cached features rather than extracting them:
    ``datasets/`` and ``scripts/extract_features.py`` are still empty stubs, and
    a VOC-scale extraction is far too slow to repeat on every training run.  When
    that cache exists it only has to write this bundle format.

Examples
--------
    python -m training.train_svm --features data/cache/features/voc07_train.npz \\
        --output-dir checkpoints/svm

    python -m training.train_svm --features bundle.npz --classes cat,dog \\
        --weighted --vocabulary-size 4000 --families 3
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from recognition.hik_svm import (
    DEFAULT_C,
    DEFAULT_CHUNK_SIZE,
    save_model,
    spatial_kernel_weights,
    train_hik_svm,
)
from recognition.spatial_pyramid import SpatialLevel, SpatialPyramid

__all__ = ["load_training_bundle", "main"]

logger = logging.getLogger(__name__)


def _load_config(path: str | Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        return {}
    with open(config_path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_training_bundle(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read a cached ``features`` / ``labels`` / ``class_names`` bundle.

    Parameters
    ----------
    path : str or Path
        ``.npz`` file; loaded with ``allow_pickle=False``.

    Returns
    -------
    features : numpy.ndarray
        Shape ``(N, D)``, float32.
    labels : numpy.ndarray
        Shape ``(N, K)``, int32, entries ``+1`` / ``-1``.
    class_names : list[str]
        Length ``K``.
    """
    with np.load(Path(path), allow_pickle=False) as data:
        features = np.asarray(data["features"], dtype=np.float32)
        labels = np.asarray(data["labels"]).astype(np.int32)
        class_names = [str(name) for name in np.asarray(data["class_names"]).tolist()]

    if features.ndim != 2:
        raise ValueError(f"features must be (N, D), got {features.shape}")
    if labels.ndim == 1:
        labels = labels[:, np.newaxis]
    if labels.shape[0] != features.shape[0]:
        raise ValueError(
            f"{features.shape[0]} feature rows but {labels.shape[0]} label rows"
        )
    if labels.shape[1] != len(class_names):
        raise ValueError(
            f"{labels.shape[1]} label columns but {len(class_names)} class names"
        )
    return features, labels, class_names


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--features", type=Path, required=True, help="Cached .npz bundle")
    parser.add_argument("--config", type=Path, default=None, help="YAML config for defaults")
    parser.add_argument("--classes", default=None, help="Comma-separated subset of classes")
    parser.add_argument("--C", type=float, default=None, help="SVM regularisation")
    parser.add_argument("--chunk-size", type=int, default=DEFAULT_CHUNK_SIZE)
    parser.add_argument(
        "--weighted",
        action="store_true",
        help="Weight the kernel by the spatial-pyramid cell weights (TPAMI 2010 eq. 20)",
    )
    parser.add_argument("--vocabulary-size", type=int, default=None, help="V, for --weighted")
    parser.add_argument("--families", type=int, default=None, help="Descriptor families")
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/svm"))
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s"
    )

    config = _load_config(args.config)
    recognition_config = _load_config(Path("configs/recognition.yaml"))
    classifier_config = recognition_config.get("classifier", {})
    pyramid_config = recognition_config.get("spatial_pyramid", {})
    vocabulary_config = recognition_config.get("vocabulary", {})

    regularisation = args.C if args.C is not None else float(
        config.get("svm", {}).get("C", classifier_config.get("C", DEFAULT_C))
    )
    features, labels, class_names = load_training_bundle(args.features)

    selected = class_names
    if args.classes:
        requested = [name.strip() for name in args.classes.split(",") if name.strip()]
        missing = sorted(set(requested) - set(class_names))
        if missing:
            raise SystemExit(f"unknown class(es) in the bundle: {missing}")
        selected = requested

    kernel_weights = None
    if args.weighted:
        divisions = pyramid_config.get("divisions", [1, 2, 3, 4])
        pyramid = SpatialPyramid(tuple(SpatialLevel(d, d) for d in divisions))
        vocabulary_size = args.vocabulary_size or int(vocabulary_config.get("size", 4096))
        families = args.families or 1
        kernel_weights = spatial_kernel_weights(pyramid, vocabulary_size, families)
        if kernel_weights.shape[0] != features.shape[1]:
            raise SystemExit(
                f"weighted kernel needs {kernel_weights.shape[0]} dimensions "
                f"({families} families x {pyramid.num_cells} cells x {vocabulary_size} words) "
                f"but the features have {features.shape[1]}"
            )

    print("=== Configuration ===")
    print(f"features          : {features.shape} {features.dtype}")
    print(f"classes           : {len(selected)} of {len(class_names)}")
    print(f"C                 : {regularisation}")
    print(f"kernel            : histogram intersection"
          f"{' (spatial-pyramid weighted)' if kernel_weights is not None else ''}")
    print(f"output            : {args.output_dir}")
    print()
    print("=== Training ===")
    print(f"{'class':>14} {'pos':>6} {'neg':>7} {'SV':>6} {'seconds':>9}")

    total_start = time.perf_counter()
    for class_name in selected:
        column = class_names.index(class_name)
        class_labels = labels[:, column]
        start = time.perf_counter()
        model = train_hik_svm(
            features,
            class_labels,
            class_name,
            kernel_weights=kernel_weights,
            C=regularisation,
            chunk_size=args.chunk_size,
            metadata={"source": str(args.features)},
        )
        elapsed = time.perf_counter() - start
        save_model(model, args.output_dir / f"{class_name}.npz")
        print(
            f"{class_name:>14} {int(np.sum(class_labels == 1)):6d} "
            f"{int(np.sum(class_labels == -1)):7d} {model.num_support_vectors:6d} "
            f"{elapsed:9.3f}"
        )

    print()
    print(f"total: {time.perf_counter() - total_start:.3f} s")
    print(f"models written to {args.output_dir}")
    print()
    print("Note: these are the paper's *initial* models. Hard-negative mining and")
    print("retraining (ICCV 2011 Sec. 4) are Phase 11 and were not run.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
