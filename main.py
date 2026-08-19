"""Single-image demo entry point.

Phase 1 scope
-------------
Right now this runs only the graph-based initial segmentation of

    P. F. Felzenszwalb and D. P. Huttenlocher, "Efficient Graph-Based Image
    Segmentation", IJCV 59(2):167-181, 2004

and prints the shape trace of every stage::

    image (H, W, 3)
        -> smoothed image (H, W, 3)
        -> pixel graph: H*W nodes, E edges
        -> union-find merging
        -> label map (H, W) with R regions

Later phases (Selective Search grouping, proposals, recognition) will be added
as additional stages of this same demo; the heavy pipelines stay in ``scripts/``
and ``experiments/``.

Examples
--------
    python main.py --image path/to/image.jpg --verbose
    python main.py --k 150 --min-size 20 --save-visualization outputs/figures/demo.png
    python main.py            # runs on a deterministic synthetic image
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from segmentation.felzenszwalb import segment_image

logger = logging.getLogger("main")

DEFAULT_CONFIG = Path("configs/segmentation.yaml")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a plain dict."""
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as an ``(H, W, 3)`` uint8 RGB array."""
    from PIL import Image

    with Image.open(path) as handle:
        return np.asarray(handle.convert("RGB"), dtype=np.uint8)


def synthetic_image(height: int = 120, width: int = 160, seed: int = 0) -> np.ndarray:
    """Build a deterministic test image so the demo runs without any dataset.

    The image contains three flat colour regions, one smooth gradient region and
    a little additive noise -- enough to exercise the adaptive predicate.

    Returns
    -------
    numpy.ndarray
        Shape ``(height, width, 3)``, dtype uint8.
    """
    rng = np.random.default_rng(seed)
    image = np.zeros((height, width, 3), dtype=np.float32)
    image[:, :] = (30.0, 30.0, 40.0)
    image[: height // 2, : width // 2] = (200.0, 60.0, 60.0)
    image[height // 3 : 2 * height // 3, width // 2 :] = (60.0, 180.0, 90.0)
    # A horizontal gradient: locally smooth, globally very different.
    gradient = np.linspace(0.0, 200.0, width, dtype=np.float32)
    image[2 * height // 3 :, :] = gradient[None, :, None]
    image += rng.normal(0.0, 3.0, size=image.shape).astype(np.float32)
    return np.clip(image, 0, 255).astype(np.uint8)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", type=Path, default=None, help="Input image (default: synthetic)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="YAML config file")
    parser.add_argument("--sigma", type=float, default=None, help="Gaussian sigma override")
    parser.add_argument("--k", type=float, default=None, help="Felzenszwalb k override")
    parser.add_argument("--min-size", type=int, default=None, help="Minimum region size override")
    parser.add_argument("--connectivity", type=int, choices=(4, 8), default=None)
    parser.add_argument(
        "--color-handling",
        choices=("single_graph", "per_channel_intersection"),
        default=None,
        help="Colour handling (paper Section 5)",
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Seed for the synthetic image/colours"
    )
    parser.add_argument(
        "--save-visualization",
        type=Path,
        default=None,
        help="Write a random-colour region image and a boundary overlay here",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="Enable the shape-trace log")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(name)s: %(message)s",
    )

    config = load_config(args.config) if args.config and Path(args.config).exists() else {}
    gaussian_config = config.get("gaussian", {})
    felzenszwalb_config = config.get("felzenszwalb", {})

    # Core algorithms receive every parameter explicitly; the config is resolved
    # here, at the entry point, and never read from inside an algorithm module.
    seed = args.seed if args.seed is not None else int(config.get("seed", 0))
    params = {
        "sigma": args.sigma if args.sigma is not None else float(gaussian_config.get("sigma", 0.8)),
        "truncate": float(gaussian_config.get("truncate", 4.0)),
        "border_mode": str(gaussian_config.get("border_mode", "edge")),
        "k": args.k if args.k is not None else float(felzenszwalb_config.get("k", 300.0)),
        "min_size": args.min_size
        if args.min_size is not None
        else int(felzenszwalb_config.get("min_size", 0)),
        "connectivity": args.connectivity
        if args.connectivity is not None
        else int(felzenszwalb_config.get("connectivity", 8)),
        "edge_weight": str(felzenszwalb_config.get("edge_weight", "euclidean")),
        "color_handling": args.color_handling
        if args.color_handling is not None
        else str(felzenszwalb_config.get("color_handling", "single_graph")),
    }

    if args.image is not None:
        image = load_image(args.image)
        source = str(args.image)
    else:
        image = synthetic_image(seed=seed)
        source = f"<synthetic seed={seed}>"

    result = segment_image(image, **params)
    sizes = result.component_sizes()

    print("=== Configuration ===")
    print(f"source            : {source}")
    print(f"config            : {args.config}")
    for name, value in params.items():
        print(f"{name:<18}: {value}")
    variant = (
        "Algorithm 1 only (paper-faithful)"
        if params["min_size"] == 0
        else "Algorithm 1 + min_size post-processing (NOT part of the paper)"
    )
    print(f"{'variant':<18}: {variant}")
    print()
    print("=== Shape trace ===")
    print(f"Input image       : {image.shape} {image.dtype}")
    print(f"Smoothed image    : {image.shape} float32 (sigma={params['sigma']})")
    print(f"Graph nodes       : {result.num_nodes}")
    print(f"Graph edges       : {result.num_edges}")
    print(f"Initial regions   : {result.num_components}")
    print(f"Label map         : {result.label_map.shape} {result.label_map.dtype}")
    print(
        f"Region sizes      : min={int(sizes.min())} "
        f"median={int(np.median(sizes))} max={int(sizes.max())} (pixels)"
    )
    print()
    print("=== Timing (s) ===")
    for stage, seconds in result.timings.items():
        print(f"{stage:<18}: {seconds:.3f}")

    if args.save_visualization is not None:
        from visualization.segmentation import (
            draw_segmentation_boundaries,
            label_map_to_color_image,
            save_image,
        )

        destination = Path(args.save_visualization)
        regions_path = save_image(
            label_map_to_color_image(result.label_map, seed=seed), destination
        )
        overlay_path = save_image(
            draw_segmentation_boundaries(image, result.label_map),
            destination.with_name(f"{destination.stem}_boundaries{destination.suffix}"),
        )
        print()
        print("=== Visualisation ===")
        print(f"regions           : {regions_path}")
        print(f"boundaries        : {overlay_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
