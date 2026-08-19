"""Tests for pixel-graph construction (Phase 1).

The graph is the first change of data representation in the pipeline
(dense ``(H, W, C)`` array -> sparse edge list), so these tests check the edge
count, uniqueness, endpoint validity and the weight function itself.
"""

from __future__ import annotations

import numpy as np
import pytest

from segmentation.graph import (
    Edge,
    build_pixel_graph,
    expected_num_edges,
)


def _undirected_edge_set(graph) -> set[frozenset[int]]:
    return {frozenset((a, b)) for a, b in zip(graph.src.tolist(), graph.dst.tolist())}


def test_edge_count_matches_closed_form_4_connectivity() -> None:
    height, width = 3, 4
    image = np.zeros((height, width, 3), dtype=np.float32)
    graph = build_pixel_graph(image, connectivity=4)

    # 3 rows x 3 horizontal edges + 2 row-gaps x 4 vertical edges = 9 + 8 = 17
    assert expected_num_edges(height, width, 4) == 17
    assert graph.num_edges == 17
    assert graph.num_nodes == 12


def test_edge_count_matches_closed_form_8_connectivity() -> None:
    height, width = 3, 4
    image = np.zeros((height, width, 3), dtype=np.float32)
    graph = build_pixel_graph(image, connectivity=8)

    # 17 (as above) + 2 * (3-1) * (4-1) = 17 + 12 = 29 diagonals included
    assert expected_num_edges(height, width, 8) == 29
    assert graph.num_edges == 29


def test_edges_are_unique_and_have_no_self_loops() -> None:
    image = np.zeros((5, 6), dtype=np.float32)
    graph = build_pixel_graph(image, connectivity=8)

    assert np.all(graph.src != graph.dst)
    assert len(_undirected_edge_set(graph)) == graph.num_edges
    assert graph.src.min() >= 0 and graph.src.max() < graph.num_nodes
    assert graph.dst.min() >= 0 and graph.dst.max() < graph.num_nodes


def test_edge_arrays_have_documented_dtypes_and_shapes() -> None:
    image = np.zeros((4, 4, 3), dtype=np.float32)
    graph = build_pixel_graph(image)

    assert graph.src.dtype == np.int32
    assert graph.dst.dtype == np.int32
    assert graph.weight.dtype == np.float32
    assert graph.src.shape == graph.dst.shape == graph.weight.shape == (graph.num_edges,)
    assert graph.num_channels == 3


def test_neighbourhood_of_a_centre_pixel_is_complete() -> None:
    """In a 3x3 image the centre pixel must touch all 8 neighbours."""
    graph = build_pixel_graph(np.zeros((3, 3), dtype=np.float32), connectivity=8)
    centre = graph.pixel_to_node(1, 1)
    neighbours = {
        (a if b == centre else b)
        for a, b in zip(graph.src.tolist(), graph.dst.tolist())
        if centre in (a, b)
    }
    assert neighbours == {0, 1, 2, 3, 5, 6, 7, 8}


def test_pixel_node_index_round_trip() -> None:
    graph = build_pixel_graph(np.zeros((4, 7), dtype=np.float32))
    for y in range(4):
        for x in range(7):
            node = graph.pixel_to_node(y, x)
            assert node == y * 7 + x
            assert graph.node_to_pixel(node) == (y, x)


def test_greyscale_weight_is_absolute_intensity_difference() -> None:
    """Paper Section 5: w(v_i, v_j) = |I(p_i) - I(p_j)| for intensity images."""
    image = np.array([[0.0, 10.0], [30.0, 70.0]], dtype=np.float32)
    graph = build_pixel_graph(image, connectivity=4)

    weight_by_pair = {
        frozenset((a, b)): w
        for a, b, w in zip(graph.src.tolist(), graph.dst.tolist(), graph.weight.tolist())
    }
    assert weight_by_pair[frozenset((0, 1))] == pytest.approx(10.0)  # |0 - 10|
    assert weight_by_pair[frozenset((0, 2))] == pytest.approx(30.0)  # |0 - 30|
    assert weight_by_pair[frozenset((1, 3))] == pytest.approx(60.0)  # |10 - 70|
    assert weight_by_pair[frozenset((2, 3))] == pytest.approx(40.0)  # |30 - 70|


def test_colour_weight_is_euclidean_distance_over_channels() -> None:
    image = np.zeros((1, 2, 3), dtype=np.float32)
    image[0, 1] = (3.0, 4.0, 0.0)
    graph = build_pixel_graph(image, connectivity=4)

    assert graph.num_edges == 1
    assert graph.weight[0] == pytest.approx(5.0)  # sqrt(3^2 + 4^2)


def test_l1_weight_function() -> None:
    image = np.zeros((1, 2, 3), dtype=np.float32)
    image[0, 1] = (3.0, 4.0, 1.0)
    graph = build_pixel_graph(image, connectivity=4, weight="l1")
    assert graph.weight[0] == pytest.approx(8.0)


def test_weights_are_non_negative_and_symmetric_in_the_two_endpoints() -> None:
    rng = np.random.default_rng(0)
    image = rng.uniform(0, 255, size=(6, 5, 3)).astype(np.float32)
    graph = build_pixel_graph(image)
    assert np.all(graph.weight >= 0.0)

    flipped = build_pixel_graph(image[::-1].copy())
    # Flipping the image must not change the multiset of edge weights.
    assert np.allclose(np.sort(graph.weight), np.sort(flipped.weight))


def test_iter_edges_yields_matching_dataclasses() -> None:
    image = np.arange(6, dtype=np.float32).reshape(2, 3)
    graph = build_pixel_graph(image, connectivity=4)

    edges = list(graph.iter_edges())
    assert len(edges) == graph.num_edges
    assert all(isinstance(edge, Edge) for edge in edges)
    assert edges[0] == graph.edge(0)
    assert edges[0].a == int(graph.src[0])
    assert edges[0].weight == pytest.approx(float(graph.weight[0]))


def test_single_pixel_image_has_no_edges() -> None:
    graph = build_pixel_graph(np.zeros((1, 1, 3), dtype=np.float32))
    assert graph.num_nodes == 1
    assert graph.num_edges == 0


def test_invalid_arguments_are_rejected() -> None:
    image = np.zeros((3, 3, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        build_pixel_graph(image, connectivity=6)
    with pytest.raises(ValueError):
        build_pixel_graph(image, weight="chi2")
    with pytest.raises(TypeError):
        build_pixel_graph(np.zeros((3, 3, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        build_pixel_graph(np.zeros((3, 3, 3, 2), dtype=np.float32))
