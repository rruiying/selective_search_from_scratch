"""Selective Search: region representation, descriptors, grouping and proposals.

Implemented so far::

    label map (H, W)  ->  dict[int, Region]  +  dict[int, set[int]]     [Phase 2]
                          R region records      sparse adjacency graph

    RGB image (H, W, 3) -> colour space (H, W, C)                       [Phase 3]
                        -> per-region colour histogram   (75,)  for C=3
                        -> per-region texture histogram  (240,) for C=3

    Region pair          -> similarity in [0, #terms]                   [Phase 4]
                            (IJCV 2013 eq. (6) / ICCV 2011 Sec. 3.1)

    Regions + RAG        -> hierarchy: 2*N0-1 regions, N0-1 merges       [Phase 5]
                            (IJCV 2013 Algorithm 1)

    Hierarchies          -> ranked, deduplicated proposals -> (M, 4)     [Phase 6]
                            (IJCV 2013 Sec. 3.3)

This completes the core Selective Search proposal generator; the recognition
pipeline (Phases 7-10) is not implemented yet.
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
from selective_search.hierarchical_grouping import (
    GroupingResult,
    MergeRecord,
    group_regions,
    merge_regions,
)
from selective_search.histogram import (
    l1_normalize_rows,
    merge_histograms,
    region_code_map,
)
from selective_search.proposals import (
    DiversificationSetting,
    Proposal,
    ProposalSet,
    combine_proposal_sets,
    diversification_grid,
    generate_proposals,
    parse_similarity_terms,
    proposals_from_hierarchy,
    rank_proposals,
)
from selective_search.region import BBox, Region, bbox_union, build_regions, validate_label_map
from selective_search.similarity import (
    ICCV2011,
    IJCV2013_ALL,
    IJCV2013_TEXTURE_SIZE_FILL,
    SimilarityStrategy,
    color_similarity,
    fill_similarity,
    histogram_intersection,
    similarity,
    similarity_unchecked,
    size_similarity,
    texture_similarity,
    validate_similarity_inputs,
)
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
    "ICCV2011",
    "IJCV2013_ALL",
    "IJCV2013_TEXTURE_SIZE_FILL",
    "COLOR_HISTOGRAM_BINS",
    "COLOR_SPACES",
    "GroupingResult",
    "MergeRecord",
    "Proposal",
    "ProposalSet",
    "DiversificationSetting",
    "Region",
    "SimilarityStrategy",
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
    "color_similarity",
    "combine_proposal_sets",
    "compute_color_histograms",
    "compute_texture_histograms",
    "convert_color_space",
    "diversification_grid",
    "generate_proposals",
    "group_regions",
    "fill_similarity",
    "histogram_intersection",
    "l1_normalize_rows",
    "merge_histograms",
    "merge_regions",
    "num_adjacency_edges",
    "num_channels",
    "parse_similarity_terms",
    "proposals_from_hierarchy",
    "rank_proposals",
    "oriented_gaussian_derivatives",
    "region_code_map",
    "similarity",
    "similarity_unchecked",
    "size_similarity",
    "texture_histogram_dimension",
    "texture_similarity",
    "validate_adjacency",
    "validate_similarity_inputs",
    "validate_label_map",
]
