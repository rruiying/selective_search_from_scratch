"""Tests for the Phase 2 Region Adjacency Graph.

The neighbourhood convention under test is the **4-neighbourhood**, taken from
the Selective Search reference code (``mexFelzenSegmentIndex.cpp``, J. Uijlings
2012), which marks only the pixel above and the pixel to the left as neighbours.
See the provenance discussion in ``selective_search/adjacency.py``.
"""

from __future__ import annotations

import numpy as np
import pytest

from selective_search.adjacency import (
    adjacency_edges,
    build_adjacency,
    num_adjacency_edges,
    validate_adjacency,
)
from selective_search.region import build_regions


# ----------------------------------------------------------------------
# Hand-written label maps
# ----------------------------------------------------------------------


def test_case_a_single_region_has_no_neighbours() -> None:
    """0 0
    0 0
    """
    adjacency = build_adjacency(np.zeros((2, 2), dtype=np.int32))
    assert adjacency == {0: set()}
    assert num_adjacency_edges(adjacency) == 0
    assert adjacency_edges(adjacency) == []


def test_case_b_vertical_split_is_symmetric() -> None:
    """0 1
    0 1
    """
    label_map = np.array([[0, 1], [0, 1]], dtype=np.int32)
    adjacency = build_adjacency(label_map)

    assert adjacency == {0: {1}, 1: {0}}
    assert adjacency_edges(adjacency) == [(0, 1)]
    assert num_adjacency_edges(adjacency) == 1
    validate_adjacency(adjacency, build_regions(label_map))


def test_case_c_irregular_shapes_exact_adjacency() -> None:
    """0 0 1
    0 2 1
    2 2 1

    Region 0 touches 1 at (1,0)-(2,0); region 0 touches 2 at (1,0)-(1,1) and
    (0,1)-(0,2); region 2 touches 1 at (1,1)-(2,1) and (1,2)-(2,2).
    """
    label_map = np.array([[0, 0, 1], [0, 2, 1], [2, 2, 1]], dtype=np.int32)
    adjacency = build_adjacency(label_map)

    assert adjacency == {0: {1, 2}, 1: {0, 2}, 2: {0, 1}}
    assert adjacency_edges(adjacency) == [(0, 1), (0, 2), (1, 2)]
    validate_adjacency(adjacency, build_regions(label_map))


def test_case_d_corner_only_contact_is_not_adjacency() -> None:
    """0 1
    2 3

    Under the 4-neighbourhood, 0 touches 1 (horizontally) and 2 (vertically),
    but 0 and 3 meet only at a corner and are NOT neighbours.  Likewise 1 and 2.
    """
    label_map = np.array([[0, 1], [2, 3]], dtype=np.int32)
    adjacency = build_adjacency(label_map)

    assert adjacency[0] == {1, 2}
    assert adjacency[3] == {1, 2}
    assert 3 not in adjacency[0]
    assert 0 not in adjacency[3]
    assert 2 not in adjacency[1]
    assert adjacency_edges(adjacency) == [(0, 1), (0, 2), (1, 3), (2, 3)]


def test_case_d_corner_contact_with_explicit_8_connectivity() -> None:
    """The same map with connectivity=8 (ablation only) adds both diagonals."""
    label_map = np.array([[0, 1], [2, 3]], dtype=np.int32)
    adjacency = build_adjacency(label_map, connectivity=8)

    assert adjacency[0] == {1, 2, 3}
    assert adjacency[1] == {0, 2, 3}
    assert adjacency_edges(adjacency) == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def test_diagonal_only_touching_regions_stay_separate() -> None:
    """A checkerboard-like case where two regions share exactly one corner.

    0 0 1 1
    0 0 1 1
    1 1 0 0
    1 1 0 0

    Label 0 appears as two blocks that touch only at the centre corner; label 1
    likewise.  With 4-connectivity the two labels are neighbours (they share long
    horizontal/vertical borders), which this test pins down together with the
    corner behaviour of a genuinely isolated pair below.
    """
    label_map = np.array(
        [[0, 0, 1, 1], [0, 0, 1, 1], [1, 1, 0, 0], [1, 1, 0, 0]], dtype=np.int32
    )
    adjacency = build_adjacency(label_map)
    assert adjacency == {0: {1}, 1: {0}}

    # Now an isolated corner contact:
    #   1 0 0
    #   0 3 0
    #   0 0 2
    # the single pixels 1 (at 0,0) and 3 (at 1,1) touch only at a corner.
    corner_map = np.array([[1, 0, 0], [0, 3, 0], [0, 0, 2]], dtype=np.int32)
    corner_adjacency = build_adjacency(corner_map)
    assert corner_adjacency[1] == {0}
    assert 3 not in corner_adjacency[1]
    assert build_adjacency(corner_map, connectivity=8)[1] == {0, 3}


def test_case_e_single_pixel_region() -> None:
    label_map = np.zeros((3, 4), dtype=np.int32)
    label_map[1, 2] = 1
    adjacency = build_adjacency(label_map)

    assert adjacency == {0: {1}, 1: {0}}


def test_case_f_non_contiguous_labels() -> None:
    """2 2 7
    2 9 7
    """
    label_map = np.array([[2, 2, 7], [2, 9, 7]], dtype=np.int32)
    adjacency = build_adjacency(label_map)

    assert set(adjacency) == {2, 7, 9}
    assert adjacency[2] == {7, 9}
    assert adjacency[9] == {2, 7}
    assert adjacency[7] == {2, 9}
    validate_adjacency(adjacency, build_regions(label_map))


def test_very_large_labels_take_the_fallback_pair_encoding() -> None:
    """Label values beyond sqrt(2**63) must not be packed into a single int64."""
    huge = 5 * 10**9
    label_map = np.array([[huge, huge + 1], [huge, huge + 1]], dtype=np.int64)
    adjacency = build_adjacency(label_map)

    assert adjacency == {huge: {huge + 1}, huge + 1: {huge}}


def test_single_pixel_image_has_one_node_and_no_edges() -> None:
    adjacency = build_adjacency(np.array([[7]], dtype=np.int32))
    assert adjacency == {7: set()}


def test_stripes_form_a_path_graph() -> None:
    """Four vertical stripes: adjacency is the path 0-1-2-3, nothing else."""
    label_map = np.tile(np.arange(4, dtype=np.int32), (3, 1))
    adjacency = build_adjacency(label_map)

    assert adjacency == {0: {1}, 1: {0, 2}, 2: {1, 3}, 3: {2}}
    assert num_adjacency_edges(adjacency) == 3


# ----------------------------------------------------------------------
# Case H: graph invariants, on hand-written and on real segmentations
# ----------------------------------------------------------------------


def test_invariants_hold_on_a_real_segmentation() -> None:
    from segmentation.felzenszwalb import segment_image

    rng = np.random.default_rng(5)
    image = rng.integers(0, 256, size=(40, 48, 3)).astype(np.uint8)
    label_map = segment_image(image, k=100.0, min_size=10).label_map

    regions = build_regions(label_map)
    adjacency = build_adjacency(label_map)

    validate_adjacency(adjacency, regions)  # symmetry, no self-loops, closure, node set
    assert set(adjacency) == set(regions)
    assert num_adjacency_edges(adjacency) == len(adjacency_edges(adjacency))
    # A sparse graph: nowhere near the R^2 edges of a dense matrix.
    assert num_adjacency_edges(adjacency) < len(regions) ** 2


def test_adjacency_matches_a_brute_force_reference() -> None:
    """Cross-check against an explicit per-pixel scan over the 4-neighbourhood."""
    rng = np.random.default_rng(17)
    label_map = rng.integers(0, 5, size=(8, 9)).astype(np.int32)
    adjacency = build_adjacency(label_map)

    height, width = label_map.shape
    expected: dict[int, set[int]] = {int(label): set() for label in np.unique(label_map)}
    for y in range(height):
        for x in range(width):
            for dy, dx in ((0, 1), (1, 0)):
                ny, nx = y + dy, x + dx
                if ny < height and nx < width:
                    a, b = int(label_map[y, x]), int(label_map[ny, nx])
                    if a != b:
                        expected[a].add(b)
                        expected[b].add(a)
    assert adjacency == expected


def test_validate_adjacency_detects_broken_graphs() -> None:
    with pytest.raises(ValueError, match="own neighbour"):
        validate_adjacency({0: {0}})
    with pytest.raises(ValueError, match="unknown neighbour"):
        validate_adjacency({0: {1}})
    with pytest.raises(ValueError, match="not symmetric"):
        validate_adjacency({0: {1}, 1: set()})
    with pytest.raises(ValueError, match="disagree"):
        label_map = np.array([[0, 1]], dtype=np.int32)
        validate_adjacency({0: {1}, 1: {0}, 2: set()}, build_regions(label_map))


def test_invalid_connectivity_rejected() -> None:
    with pytest.raises(ValueError):
        build_adjacency(np.zeros((2, 2), dtype=np.int32), connectivity=6)


def test_input_validation_is_shared_with_build_regions() -> None:
    with pytest.raises(ValueError):
        build_adjacency(np.zeros((2, 2, 3), dtype=np.int32))
    with pytest.raises(TypeError):
        build_adjacency(np.zeros((2, 2), dtype=np.float64))
    with pytest.raises(ValueError):
        build_adjacency(np.array([[0, -3]], dtype=np.int32))
