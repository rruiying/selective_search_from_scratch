"""Phase 1: graph-based initial segmentation (Felzenszwalb & Huttenlocher, IJCV 2004).

Public data flow::

    image (H, W, 3)
        -> gaussian.gaussian_blur          -> (H, W, 3)
        -> graph.build_pixel_graph         -> edge list: src/dst/weight, each (E,)
        -> felzenszwalb.segment_graph      -> union_find.DisjointSetForest over H*W
        -> felzenszwalb.segment_image      -> SegmentationResult(label_map=(H, W))
"""

from __future__ import annotations

from segmentation.felzenszwalb import (
    COLOR_HANDLING_MODES,
    SegmentationResult,
    enforce_minimum_component_size,
    segment_graph,
    segment_image,
)
from segmentation.gaussian import gaussian_blur, gaussian_kernel_1d
from segmentation.graph import (
    Edge,
    NEIGHBOR_OFFSETS,
    PixelGraph,
    build_pixel_graph,
    expected_num_edges,
)
from segmentation.union_find import DisjointSetForest

__all__ = [
    "COLOR_HANDLING_MODES",
    "DisjointSetForest",
    "Edge",
    "NEIGHBOR_OFFSETS",
    "PixelGraph",
    "SegmentationResult",
    "build_pixel_graph",
    "enforce_minimum_component_size",
    "expected_num_edges",
    "gaussian_blur",
    "gaussian_kernel_1d",
    "segment_graph",
    "segment_image",
]
