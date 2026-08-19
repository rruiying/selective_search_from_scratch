"""Single-image demo entry point.

Scope so far (Phases 1-2)
-------------------------
Graph-based initial segmentation --

    P. F. Felzenszwalb and D. P. Huttenlocher, "Efficient Graph-Based Image
    Segmentation", IJCV 59(2):167-181, 2004

-- followed by the Selective Search region layer, printing the shape trace of
every stage::

    image (H, W, 3)
        -> smoothed image (H, W, 3)
        -> pixel graph: H*W nodes, E edges          [dense array -> edge list]
        -> union-find merging
        -> label map (H, W) with R regions          [back to a dense array]
        -> R Region records + sparse adjacency graph  [array -> objects + graph]
        -> per-region colour (75-d) and texture (240-d) histograms
        -> greedy hierarchical grouping -> 2*N0-1 regions, one root
        -> ranked, deduplicated object proposals -> boxes (M, 4)
        -> per-proposal local descriptors (K_i, 128 / 384)   [--descriptors]
        -> visual words (K_i,) -> bag-of-words (V,)          [--descriptors]
        -> spatial pyramid pooling -> (C*V,)                 [--descriptors]
        -> HIK SVM decision scores                           [--descriptors]
        -> detections after per-class duplicate suppression  [--descriptors]

Later phases (histograms, similarities, hierarchical grouping, proposals,
recognition) will be added as further stages of this same demo; the heavy
pipelines stay in ``scripts/`` and ``experiments/``.

Examples
--------
    python main.py --image path/to/image.jpg --verbose
    python main.py --k 150 --min-size 20 --save-visualization outputs/figures/demo.png
    python main.py            # runs on a deterministic synthetic image
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from segmentation.felzenszwalb import segment_image
from selective_search.adjacency import build_adjacency, num_adjacency_edges
from selective_search.color_hist import attach_color_histograms
from selective_search.color_space import convert_color_space, num_channels
from selective_search.hierarchical_grouping import group_regions
from recognition.bow import encode_bow
from recognition.hik_svm import spatial_kernel_weights, train_hik_svm
from detection.detector import detect_class
from recognition.spatial_pyramid import IJCV2013_PYRAMID, encode_spatial_bow
from recognition.color_sift import extract_proposal_descriptors
from recognition.vocabulary import build_vocabulary, sample_descriptors
from selective_search.proposals import generate_proposals
from selective_search.region import build_regions
from selective_search.similarity import SimilarityStrategy
from selective_search.texture_hist import attach_texture_histograms

logger = logging.getLogger("main")

DEFAULT_CONFIG = Path("configs/segmentation.yaml")
SELECTIVE_SEARCH_CONFIG = Path("configs/selective_search.yaml")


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
    parser.add_argument(
        "--rag-connectivity",
        type=int,
        choices=(4, 8),
        default=4,
        help="Region-adjacency neighbourhood (4 = Selective Search reference behaviour)",
    )
    parser.add_argument(
        "--show-regions", type=int, default=5, help="How many regions to list"
    )
    parser.add_argument(
        "--color-space",
        default="rgb",
        help="Active colour space for the Phase 3 descriptors (see COLOR_SPACES)",
    )
    for term in ("color", "texture", "size", "fill"):
        parser.add_argument(
            f"--no-{term}",
            action="store_true",
            help=f"Disable the {term} similarity term (IJCV 2013 eq. (6))",
        )
    parser.add_argument(
        "--top-k", type=int, default=10, help="How many top-ranked proposals to list/draw"
    )
    parser.add_argument(
        "--min-box-size",
        type=int,
        default=None,
        help="Drop proposals narrower/shorter than this (reference default: 20)",
    )
    parser.add_argument(
        "--descriptors",
        action="store_true",
        help="Also extract SIFT/OpponentSIFT/RGB-SIFT inside the top proposal",
    )
    parser.add_argument(
        "--descriptor-step", type=int, default=4, help="Dense sampling stride (paper: 1)"
    )
    parser.add_argument(
        "--detect-proposals",
        type=int,
        default=12,
        help="Proposals to score in the toy detection demo (the paper scores all)",
    )
    parser.add_argument(
        "--demo-vocabulary-size",
        type=int,
        default=64,
        help="Words in the throwaway demo codebook (the paper uses 4096, trained offline)",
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
    # ---- Phase 2: dense label map -> region records + sparse adjacency graph ----
    region_start = time.perf_counter()
    regions = build_regions(result.label_map)
    adjacency = build_adjacency(result.label_map, connectivity=args.rag_connectivity)
    region_seconds = time.perf_counter() - region_start
    edge_count = num_adjacency_edges(adjacency)
    neighbour_counts = np.array([len(n) for n in adjacency.values()], dtype=np.int64)

    print(f"Regions           : {len(regions)} (dict[int, Region])")
    print(
        f"RAG               : {len(adjacency)} nodes, {edge_count} edges "
        f"(sparse dict[int, set[int]], {args.rag_connectivity}-neighbourhood)"
    )
    print(
        f"Neighbours/region : min={int(neighbour_counts.min())} "
        f"mean={neighbour_counts.mean():.1f} max={int(neighbour_counts.max())}"
    )

    # ---- Phase 3: per-region colour and texture descriptors ----
    feature_start = time.perf_counter()
    color_image = convert_color_space(image, args.color_space)
    attach_color_histograms(regions, color_image, result.label_map)
    attach_texture_histograms(regions, color_image, result.label_map)
    feature_seconds = time.perf_counter() - feature_start

    channels = num_channels(args.color_space)
    first = next(iter(regions.values()))
    assert first.color_hist is not None and first.texture_hist is not None
    print(
        f"Colour space      : {args.color_space} -> {color_image.shape} "
        f"({channels} channel{'s' if channels > 1 else ''})"
    )
    print(f"Colour descriptor : {first.color_hist.shape} per region (D_color)")
    print(f"Texture descriptor: {first.texture_hist.shape} per region (D_texture)")

    print()
    print(f"=== First {min(args.show_regions, len(regions))} regions ===")
    header = f"{'id':>6} {'size':>8} {'bbox [x1,y1,x2,y2)':>26} {'nbrs':>5}"
    print(f"{header} {'colour':>16} {'texture':>16}")
    for region in list(regions.values())[: args.show_regions]:
        box = region.bbox.as_tuple()
        color_hist = region.color_hist
        texture_hist = region.texture_hist
        assert color_hist is not None and texture_hist is not None
        color_summary = f"{color_hist.shape[0]}d sum={color_hist.sum():.3f}"
        texture_summary = f"{texture_hist.shape[0]}d sum={texture_hist.sum():.3f}"
        print(
            f"{region.id:6d} {region.size:8d} {str(box):>26} "
            f"{len(adjacency[region.id]):5d} {color_summary:>16} {texture_summary:>16}"
        )


    # ---- Phase 5: greedy hierarchical grouping (IJCV 2013 Algorithm 1) ----
    grouping_start = time.perf_counter()
    # Terms come from configs/selective_search.yaml; the --no-<term> flags override.
    similarity_config = (
        load_config(SELECTIVE_SEARCH_CONFIG) if SELECTIVE_SEARCH_CONFIG.exists() else {}
    )
    terms = similarity_config.get("similarity", {})
    strategy = SimilarityStrategy(
        color=bool(terms.get("color", True)) and not args.no_color,
        texture=bool(terms.get("texture", True)) and not args.no_texture,
        size=bool(terms.get("size", True)) and not args.no_size,
        fill=bool(terms.get("fill", True)) and not args.no_fill,
        paper=str(terms.get("paper", "ijcv2013")),
    )
    hierarchy = group_regions(regions, adjacency, image.shape[0] * image.shape[1], strategy)
    grouping_seconds = time.perf_counter() - grouping_start

    print()
    print("=== Hierarchy ===")
    print(f"Similarity terms  : {' + '.join(strategy.active_terms)} (max {strategy.maximum:.0f})")
    print(f"Initial regions   : {hierarchy.num_initial_regions}")
    print(f"Initial RAG edges : {edge_count}")
    print(f"Merges            : {hierarchy.num_merges}")
    print(f"Generated regions : {hierarchy.num_generated_regions} (= 2*N0 - 1)")
    print(f"Root region       : id={hierarchy.root_id} size={hierarchy.root.size} "
          f"bbox={hierarchy.root.bbox.as_tuple()}")
    if hierarchy.merge_history:
        first_merge = hierarchy.merge_history[0]
        last_merge = hierarchy.merge_history[-1]
        print(
            f"First merge       : {first_merge.left_id} + {first_merge.right_id} "
            f"-> {first_merge.new_id} (s={first_merge.similarity:.4f})"
        )
        print(
            f"Last merge        : {last_merge.left_id} + {last_merge.right_id} "
            f"-> {last_merge.new_id} (s={last_merge.similarity:.4f})"
        )


    # ---- Phase 6: hierarchy regions -> ranked, deduplicated proposals ----
    proposal_start = time.perf_counter()
    proposal_config = similarity_config.get("proposal", {})
    raw = generate_proposals(
        {args.color_space + f"_k{params['k']:g}": hierarchy},
        seed=int(proposal_config.get("seed", 0)),
        min_box_size=args.min_box_size
        if args.min_box_size is not None
        else int(proposal_config.get("min_box_size", 0)),
        remove_duplicates=False,
    )
    proposals = generate_proposals(
        {args.color_space + f"_k{params['k']:g}": hierarchy},
        seed=int(proposal_config.get("seed", 0)),
        min_box_size=args.min_box_size
        if args.min_box_size is not None
        else int(proposal_config.get("min_box_size", 0)),
        remove_duplicates=bool(proposal_config.get("remove_duplicates", True)),
    )
    proposal_seconds = time.perf_counter() - proposal_start

    print()
    print("=== Proposals ===")
    print(f"Hierarchy regions : {hierarchy.num_generated_regions}")
    print(f"Raw proposals     : {len(raw)} (after min-size filter)")
    print(f"Unique proposals  : {len(proposals)}")
    print(f"Proposal boxes    : {proposals.boxes.shape} {proposals.boxes.dtype}")
    print("Ranking           : v = RND * i, ascending (lower is better)")
    print()
    print(f"=== Top {min(args.top_k, len(proposals))} proposals ===")
    print(f"{'rank':>5} {'bbox [x1,y1,x2,y2)':>26} {'priority':>10} {'i':>5} {'source':>8}")
    for rank, proposal in enumerate(proposals.top_k(args.top_k), start=1):
        source = "initial" if proposal.is_initial_region else "merge"
        print(
            f"{rank:5d} {str(proposal.bbox.as_tuple()):>26} {proposal.priority:10.4f} "
            f"{proposal.hierarchy_position:5d} {source:>8}"
        )


    # ---- Phase 7: local descriptors inside the top-ranked proposal ----
    if args.descriptors and len(proposals):
        descriptor_start = time.perf_counter()
        rng_demo = np.random.default_rng(0)
        best = proposals[0]
        crop = image[best.bbox.y1 : best.bbox.y2, best.bbox.x1 : best.bbox.x2]
        print()
        print("=== Local descriptors (top proposal) ===")
        print(f"Proposal bbox     : {best.bbox.as_tuple()}")
        print(f"Crop shape        : {crop.shape}")
        print(f"Sampling          : step={args.descriptor_step} support=16 (single scale)")
        print(f"{'type':>14} {'K':>7} {'D':>5} {'descriptors':>16} {'positions':>12}")
        for descriptor_type in ("sift", "opponentsift", "rgbsift"):
            local = extract_proposal_descriptors(
                image, best.bbox, descriptor_type, step=args.descriptor_step
            )
            print(
                f"{descriptor_type:>14} {local.num_descriptors:7d} {local.dimension:5d} "
                f"{str(local.descriptors.shape):>16} {str(local.positions.shape):>12}"
            )

        # ---- Phase 8: descriptors -> visual words -> bag-of-words ----
        # A demo-sized codebook trained on this one crop; a real vocabulary is
        # built offline over the training set by training/build_vocabulary.py.
        local = extract_proposal_descriptors(
            image, best.bbox, "sift", step=args.descriptor_step
        )
        if local.num_descriptors >= args.demo_vocabulary_size:
            training = sample_descriptors(
                [local.descriptors], max_descriptors=5000, seed=0
            )
            vocabulary = build_vocabulary(
                training,
                size=args.demo_vocabulary_size,
                descriptor_type="sift",
                method="minibatch_kmeans",
                seed=0,
            )
            word_ids = vocabulary.assign(local.descriptors)
            histogram = encode_bow(local.descriptors, vocabulary)
            print()
            print("=== Bag of visual words (demo codebook, not the paper's 4096) ===")
            print(f"descriptors       : {local.descriptors.shape}")
            print(f"vocabulary        : {vocabulary.centers.shape}")
            print(f"word ids          : {word_ids.shape} in [0, {vocabulary.size})")
            print(f"bow histogram     : {histogram.shape}  sum={histogram.sum():.6f}")
            print(f"non-empty words   : {int(np.count_nonzero(histogram))}/{vocabulary.size}")

            # ---- Phase 9: the same words, pooled over the spatial pyramid ----
            pyramid = IJCV2013_PYRAMID
            spatial = encode_spatial_bow(
                word_ids,
                local.positions,
                best.bbox.width,
                best.bbox.height,
                vocabulary.size,
                pyramid,
            )
            per_cell = spatial.reshape(pyramid.num_cells, vocabulary.size)
            occupied = int(np.count_nonzero(per_cell.sum(axis=1)))
            print()
            print("=== Spatial pyramid ===")
            print(f"layout            : {pyramid.describe()}")
            print(f"global bow        : {histogram.shape}")
            print(f"spatial feature   : {spatial.shape} (= {pyramid.num_cells} cells "
                  f"x {vocabulary.size} words)")
            print(f"non-empty cells   : {occupied}/{pyramid.num_cells}")
            print(f"non-zero entries  : {int(np.count_nonzero(spatial))}/{spatial.size}")
            print(f"per-cell sums     : min={per_cell.sum(axis=1).min():.3f} "
                  f"max={per_cell.sum(axis=1).max():.3f} (each cell L1-normalised)")
            print(
                "paper feature     : 3 families x 30 cells x 4000 words = "
                "360,000 (IJCV 2013)"
            )

            # ---- Phase 10: a toy HIK SVM over these spatial features ----
            # Two artificial classes split by the top/bottom half of the crop,
            # purely to show the shapes; no VOC annotations are involved.
            # Two artificial classes at the full feature width: one prefers the
            # crop's own word distribution, the other a shuffled one.
            shuffled = per_cell[:, rng_demo.permutation(vocabulary.size)]
            toy_features = np.vstack(
                [
                    np.repeat(spatial[None, :], 4, axis=0),
                    np.repeat(shuffled.reshape(1, -1), 4, axis=0),
                ]
            ).astype(np.float32)
            toy_features += rng_demo.random(toy_features.shape).astype(np.float32) * 0.01
            toy_labels = np.array([1, 1, 1, 1, -1, -1, -1, -1], dtype=np.int32)
            weights = spatial_kernel_weights(pyramid, vocabulary.size)
            svm = train_hik_svm(
                toy_features, toy_labels, "toy-class", kernel_weights=weights
            )
            scores = svm.decision_function(toy_features)
            print()
            print("=== HIK SVM (toy classes, not VOC) ===")
            print("kernel            : histogram intersection, spatially weighted")
            print(f"training features : {toy_features.shape}")
            print(f"positives/negatives: {int((toy_labels == 1).sum())}/"
                  f"{int((toy_labels == -1).sum())}")
            print(f"gram matrix       : ({toy_features.shape[0]}, {toy_features.shape[0]})")
            print(f"support vectors   : {svm.num_support_vectors}")
            print(f"decision scores   : {scores.shape} "
                  f"pos mean={scores[:4].mean():+.3f} neg mean={scores[4:].mean():+.3f}")
            print("note              : classifier margin (higher = better), NOT the")
            print("                    Phase 6 proposal priority (lower = better)")

            # ---- Phase 11: score every proposal and suppress duplicates ----
            # The toy model above is meaningless as a class detector; this shows
            # the shapes and the suppression step, not a real detection result.
            evaluated = proposals.top_k(args.detect_proposals)
            encoded = []
            for candidate in evaluated:
                local_descriptors = extract_proposal_descriptors(
                    image, candidate.bbox, "sift", step=args.descriptor_step
                )
                encoded.append(
                    encode_spatial_bow(
                        vocabulary.assign(local_descriptors.descriptors),
                        local_descriptors.positions,
                        candidate.bbox.width,
                        candidate.bbox.height,
                        vocabulary.size,
                        pyramid,
                    )
                )
            proposal_features = np.stack(encoded)
            raw_detections = detect_class(
                proposal_features, evaluated.boxes, svm, suppress=False
            )
            final_detections = detect_class(
                proposal_features,
                evaluated.boxes,
                svm,
                priorities=evaluated.priorities,
            )
            print()
            print("=== Detections (toy model) ===")
            print(f"proposals total   : {len(proposals)}")
            print(f"proposals scored  : {len(evaluated)} (paper scores all)")
            print(f"features          : {proposal_features.shape}")
            print(f"score range       : {raw_detections.scores.min():+.3f} .. "
                  f"{raw_detections.scores.max():+.3f}")
            print(f"pre-suppression   : {len(raw_detections)}")
            print(f"post-suppression  : {len(final_detections)} "
                  f"(IoU > 0.30 with a higher-scoring window removed)")
        descriptor_seconds = time.perf_counter() - descriptor_start
    else:
        descriptor_seconds = 0.0

    print()
    print("=== Timing (s) ===")
    for stage, seconds in result.timings.items():
        print(f"{stage:<18}: {seconds:.3f}")
    print(f"{'regions+rag':<18}: {region_seconds:.3f}")
    print(f"{'descriptors':<18}: {feature_seconds:.3f}")
    print(f"{'grouping':<18}: {grouping_seconds:.3f}")
    print(f"{'proposals':<18}: {proposal_seconds:.3f}")
    if descriptor_seconds:
        print(f"{'descriptors(SIFT)':<18}: {descriptor_seconds:.3f}")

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
        from visualization.proposals import draw_boxes

        proposal_path = save_image(
            draw_boxes(image, proposals.top_k(args.top_k).boxes),
            destination.with_name(f"{destination.stem}_proposals{destination.suffix}"),
        )
        print()
        print("=== Visualisation ===")
        print(f"regions           : {regions_path}")
        print(f"boundaries        : {overlay_path}")
        print(f"top-{args.top_k} proposals   : {proposal_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
