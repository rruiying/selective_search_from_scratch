"""Tests for Felzenszwalb-Huttenlocher graph-based segmentation (Phase 1).

All images are tiny and synthetic so that the expected number of components can
be derived by hand from the paper's predicate::

    merge (v_i, v_j)  iff  w <= MInt(C_i, C_j) = min(Int(C_i) + k/|C_i|,
                                                     Int(C_j) + k/|C_j|)

Unless stated otherwise the tests use ``sigma=0`` (no smoothing) and
``min_size=0`` (no post-processing), so that only Algorithm 1 is exercised.
"""

from __future__ import annotations

import numpy as np
import pytest

from segmentation.felzenszwalb import segment_graph, segment_image
from segmentation.graph import build_pixel_graph, expected_num_edges
from segmentation.union_find import DisjointSetForest


def _components_are_spatially_connected(label_map: np.ndarray, connectivity: int) -> bool:
    """Flood-fill check: every label must form exactly one connected blob."""
    height, width = label_map.shape
    offsets: tuple[tuple[int, int], ...]
    if connectivity == 4:
        offsets = ((0, 1), (0, -1), (1, 0), (-1, 0))
    else:
        offsets = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))

    visited = np.zeros_like(label_map, dtype=bool)
    blobs_per_label: dict[int, int] = {}
    for start_y in range(height):
        for start_x in range(width):
            if visited[start_y, start_x]:
                continue
            label = int(label_map[start_y, start_x])
            blobs_per_label[label] = blobs_per_label.get(label, 0) + 1
            stack = [(start_y, start_x)]
            visited[start_y, start_x] = True
            while stack:
                y, x = stack.pop()
                for dy, dx in offsets:
                    ny, nx = y + dy, x + dx
                    if 0 <= ny < height and 0 <= nx < width:
                        if not visited[ny, nx] and label_map[ny, nx] == label:
                            visited[ny, nx] = True
                            stack.append((ny, nx))
    return all(count == 1 for count in blobs_per_label.values())


# ----------------------------------------------------------------------
# segment_graph: the raw predicate on hand-built graphs
# ----------------------------------------------------------------------


def test_uniform_image_collapses_to_one_component() -> None:
    image = np.full((6, 6, 3), 100.0, dtype=np.float32)
    graph = build_pixel_graph(image)
    forest = segment_graph(graph, k=0.0)
    # Every weight is 0 and MInt is 0, and the predicate merges on "w <= MInt".
    assert forest.num_components == 1


def test_k_zero_with_all_distinct_pixels_merges_nothing() -> None:
    """k=0 -> tau=0 -> MInt=0 -> only zero-weight edges may merge."""
    image = np.arange(12, dtype=np.float32).reshape(3, 4)
    graph = build_pixel_graph(image, connectivity=4)
    forest = segment_graph(graph, k=0.0)
    assert forest.num_components == 12


def test_segment_graph_rejects_a_mismatched_forest() -> None:
    graph = build_pixel_graph(np.zeros((3, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        segment_graph(graph, k=1.0, forest=DisjointSetForest(5))


def test_negative_k_rejected() -> None:
    graph = build_pixel_graph(np.zeros((3, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        segment_graph(graph, k=-1.0)


# ----------------------------------------------------------------------
# segment_image: hand-derived component counts
# ----------------------------------------------------------------------


def test_step_edge_splits_or_merges_exactly_as_the_predicate_predicts() -> None:
    """4x4 image, left half 0, right half 255, 4-connectivity, min_size=0.

    Zero-weight edges merge each half into a component of size 8 with Int=0.
    The crossing edges have w=255 and MInt = min(0 + k/8, 0 + k/8) = k/8,
    so the two halves merge iff k >= 8 * 255 = 2040.
    """
    image = np.zeros((4, 4), dtype=np.float32)
    image[:, 2:] = 255.0

    below = segment_image(image, sigma=0.0, k=300.0, min_size=0, connectivity=4)
    assert below.num_components == 2

    just_above = segment_image(image, sigma=0.0, k=2040.0, min_size=0, connectivity=4)
    assert just_above.num_components == 1

    just_below = segment_image(image, sigma=0.0, k=2039.0, min_size=0, connectivity=4)
    assert just_below.num_components == 2


def test_smooth_ramp_stays_one_component_despite_large_total_range() -> None:
    """A gradient of 4 grey levels per column merges completely (k=300).

    Total intensity range is 0..252, far above any per-edge weight; the
    criterion is local and adaptive, so the ramp is a single region.
    """
    columns = np.arange(64, dtype=np.float32) * 4.0
    image = np.tile(columns, (8, 1))
    result = segment_image(image, sigma=0.0, k=300.0, min_size=0, connectivity=4)
    assert result.num_components == 1


def test_predicate_is_adaptive_not_a_fixed_colour_threshold() -> None:
    """Same maximum local difference (50), opposite outcomes.

    ramp = [0, 50, 100, 150, 200, 250]: every edge weight is 50 and the growing
    component keeps Int=50, so Int + k/|C| >= 50 and all edges merge -> 1 region.

    step = [0, 0, 0, 50, 50, 50]: the zero-weight edges first build two
    components of size 3 with Int=0, so MInt = 0 + 100/3 = 33.3 < 50 and the
    crossing edge is rejected -> 2 regions.
    """
    ramp = (np.arange(6, dtype=np.float32) * 50.0).reshape(1, 6)
    step = np.array([[0.0, 0.0, 0.0, 50.0, 50.0, 50.0]], dtype=np.float32)

    assert segment_image(ramp, sigma=0.0, k=100.0, min_size=0, connectivity=4).num_components == 1
    assert segment_image(step, sigma=0.0, k=100.0, min_size=0, connectivity=4).num_components == 2


def test_minimum_size_post_processing_absorbs_a_one_pixel_region() -> None:
    """A single bright pixel survives Algorithm 1 but is absorbed by min_size."""
    image = np.zeros((10, 10), dtype=np.float32)
    image[5, 5] = 255.0

    without = segment_image(image, sigma=0.0, k=1.0, min_size=0, connectivity=4)
    assert without.num_components == 2
    assert sorted(without.component_sizes().tolist()) == [1, 99]

    with_min_size = segment_image(image, sigma=0.0, k=1.0, min_size=5, connectivity=4)
    assert with_min_size.num_components == 1


def test_min_size_guarantee_on_a_random_image() -> None:
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(40, 40, 3)).astype(np.float32)
    result = segment_image(image, sigma=0.8, k=100.0, min_size=20)
    assert result.component_sizes().min() >= 20


def test_default_call_runs_algorithm_1_only() -> None:
    """The default parameters must not silently add the min_size post-processing."""
    rng = np.random.default_rng(29)
    image = rng.integers(0, 256, size=(24, 24, 3)).astype(np.uint8)
    default = segment_image(image)
    explicit = segment_image(image, sigma=0.8, k=300.0, min_size=0, border_mode="edge")
    assert default.params["min_size"] == 0
    assert np.array_equal(default.label_map, explicit.label_map)


# ----------------------------------------------------------------------
# label map contract
# ----------------------------------------------------------------------


def test_label_map_contract() -> None:
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(24, 32, 3)).astype(np.uint8)
    result = segment_image(image, sigma=0.8, k=300.0, min_size=20)

    assert result.label_map.shape == (24, 32)
    assert result.label_map.dtype == np.int32
    assert result.shape == (24, 32)
    assert result.num_nodes == 24 * 32
    assert result.num_edges == expected_num_edges(24, 32, 8)
    # Labels are exactly 0 .. R-1 and cover every pixel.
    assert sorted(np.unique(result.label_map).tolist()) == list(range(result.num_components))
    assert result.component_sizes().sum() == 24 * 32
    assert set(result.timings) == {"smoothing", "graph", "segment", "min_size", "relabel", "total"}
    assert result.params["k"] == 300.0
    assert "label map" in result.describe()


@pytest.mark.parametrize("connectivity", [4, 8])
def test_regions_are_spatially_connected(connectivity: int) -> None:
    rng = np.random.default_rng(11)
    image = rng.integers(0, 256, size=(16, 16, 3)).astype(np.uint8)
    result = segment_image(image, sigma=0.8, k=150.0, min_size=10, connectivity=connectivity)
    assert _components_are_spatially_connected(result.label_map, connectivity)


def test_segmentation_is_deterministic() -> None:
    rng = np.random.default_rng(5)
    image = rng.integers(0, 256, size=(20, 20, 3)).astype(np.uint8)
    first = segment_image(image, sigma=0.8, k=200.0, min_size=10)
    second = segment_image(image, sigma=0.8, k=200.0, min_size=10)
    assert np.array_equal(first.label_map, second.label_map)


def test_larger_k_never_produces_more_regions_on_this_image() -> None:
    rng = np.random.default_rng(13)
    image = rng.integers(0, 256, size=(24, 24, 3)).astype(np.uint8)
    counts = [
        segment_image(image, sigma=0.8, k=k, min_size=0).num_components
        for k in (50.0, 100.0, 300.0, 1000.0)
    ]
    assert counts == sorted(counts, reverse=True)


def test_single_pixel_image() -> None:
    result = segment_image(np.zeros((1, 1, 3), dtype=np.uint8), sigma=0.0, k=300.0, min_size=0)
    assert result.num_components == 1
    assert result.label_map.shape == (1, 1)


# ----------------------------------------------------------------------
# colour handling (paper Section 5)
# ----------------------------------------------------------------------


def test_channel_intersection_on_a_grey_image_equals_single_channel_segmentation() -> None:
    """With three identical channels the intersection is exactly one channel's result."""
    rng = np.random.default_rng(17)
    grey = rng.integers(0, 256, size=(16, 16)).astype(np.float32)
    replicated = np.repeat(grey[:, :, None], 3, axis=2)

    grey_result = segment_image(grey, sigma=0.0, k=300.0, min_size=0)
    intersected = segment_image(
        replicated, sigma=0.0, k=300.0, min_size=0, color_handling="per_channel_intersection"
    )
    assert np.array_equal(grey_result.label_map, intersected.label_map)


def test_channel_intersection_refines_every_channel_segmentation() -> None:
    """Intersecting can only split components, never merge them."""
    rng = np.random.default_rng(19)
    image = rng.integers(0, 256, size=(16, 16, 3)).astype(np.float32)

    per_channel_counts = [
        segment_image(image[:, :, c], sigma=0.0, k=300.0, min_size=0).num_components
        for c in range(3)
    ]
    intersected = segment_image(
        image, sigma=0.0, k=300.0, min_size=0, color_handling="per_channel_intersection"
    )
    assert intersected.num_components >= max(per_channel_counts)
    assert intersected.params["color_handling"] == "per_channel_intersection"


def test_invalid_color_handling_rejected() -> None:
    with pytest.raises(ValueError):
        segment_image(np.zeros((4, 4, 3), dtype=np.uint8), color_handling="hsv_magic")


def test_uint8_and_float_inputs_agree() -> None:
    rng = np.random.default_rng(23)
    image = rng.integers(0, 256, size=(12, 12, 3)).astype(np.uint8)
    from_uint8 = segment_image(image, sigma=0.8, k=300.0, min_size=10)
    from_float = segment_image(image.astype(np.float32), sigma=0.8, k=300.0, min_size=10)
    assert np.array_equal(from_uint8.label_map, from_float.label_map)


def test_smoothing_suppresses_isolated_digitisation_noise() -> None:
    """Paper Section 5: smoothing 'helps remove artifacts' before weights are computed."""
    image = np.zeros((16, 16), dtype=np.float32)
    image[8, 8] = 255.0

    unsmoothed = segment_image(image, sigma=0.0, k=1.0, min_size=0, connectivity=4)
    smoothed = segment_image(image, sigma=3.0, k=300.0, min_size=0, connectivity=4)
    assert unsmoothed.num_components == 2
    assert smoothed.num_components == 1
