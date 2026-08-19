"""Selective Search: region representation, grouping and proposals.

Phase 2 (implemented): the geometric / data-structure layer.

    label map (H, W)  ->  dict[int, Region]  +  dict[int, set[int]]
                          R region records      sparse adjacency graph

Phases 3-6 (colour and texture histograms, similarities, hierarchical grouping,
proposals) are not implemented yet.
"""

from __future__ import annotations

from selective_search.adjacency import (
    AdjacencyGraph,
    adjacency_edges,
    build_adjacency,
    num_adjacency_edges,
    validate_adjacency,
)
from selective_search.region import BBox, Region, bbox_union, build_regions, validate_label_map

__all__ = [
    "AdjacencyGraph",
    "BBox",
    "Region",
    "adjacency_edges",
    "bbox_union",
    "build_adjacency",
    "build_regions",
    "num_adjacency_edges",
    "validate_adjacency",
    "validate_label_map",
]
