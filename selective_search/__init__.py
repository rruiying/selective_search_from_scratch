"""Selective Search: region representation, descriptors, grouping and proposals.

Implemented so far::

    label map (H, W)  ->  dict[int, Region]  +  dict[int, set[int]]     [Phase 2]
                          R region records      sparse adjacency graph

    RGB image (H, W, 3) -> colour space (H, W, C)                       [Phase 3]
                        -> per-region colour histogram   (75,)  for C=3
                        -> per-region texture histogram  (240,) for C=3

Phases 4-6 (similarity measures, hierarchical grouping, proposals) are not
implemented yet.
"""

from __future__ import annotations

from selective_search.adjacency import (
    AdjacencyGraph,
    adjacency_edges,
    build_adjacency,
    num_adjacency_edges,
    validate_adjacency,
)
from selective_search.color_hist import (
    COLOR_HISTOGRAM_BINS,
    attach_color_histograms,
    color_histogram_dimension,
    compute_color_histograms,
)
from selective_search.color_space import COLOR_SPACES, convert_color_space, num_channels
from selective_search.histogram import (
    l1_normalize_rows,
    merge_histograms,
    region_code_map,
)
from selective_search.region import BBox, Region, bbox_union, build_regions, validate_label_map
from selective_search.texture_hist import (
    TEXTURE_BINS_PER_ORIENTATION,
    TEXTURE_ORIENTATIONS,
    TEXTURE_SIGMA,
    attach_texture_histograms,
    compute_texture_histograms,
    oriented_gaussian_derivatives,
    texture_histogram_dimension,
)

__all__ = [
    "AdjacencyGraph",
    "BBox",
    "COLOR_HISTOGRAM_BINS",
    "COLOR_SPACES",
    "Region",
    "TEXTURE_BINS_PER_ORIENTATION",
    "TEXTURE_ORIENTATIONS",
    "TEXTURE_SIGMA",
    "adjacency_edges",
    "attach_color_histograms",
    "attach_texture_histograms",
    "bbox_union",
    "build_adjacency",
    "build_regions",
    "color_histogram_dimension",
    "compute_color_histograms",
    "compute_texture_histograms",
    "convert_color_space",
    "l1_normalize_rows",
    "merge_histograms",
    "num_adjacency_edges",
    "num_channels",
    "oriented_gaussian_derivatives",
    "region_code_map",
    "texture_histogram_dimension",
    "validate_adjacency",
    "validate_label_map",
]
