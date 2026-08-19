"""Tests for the Phase 4 region-pair similarities.

All expectations are computed by hand from the published formulas:

    IJCV 2013 eq. (1)  s_colour  = sum_k min(c_i^k, c_j^k)
    IJCV 2013 eq. (3)  s_texture = sum_k min(t_i^k, t_j^k)
    IJCV 2013 eq. (4)  s_size    = 1 - (|a| + |b|) / |im|
    IJCV 2013 eq. (5)  s_fill    = 1 - (|BB_ab| - |a| - |b|) / |im|
    IJCV 2013 eq. (6)  s         = unweighted sum of the enabled terms
    ICCV 2011 §3.1     S         = S_size + S_texture
"""

from __future__ import annotations

import numpy as np
import pytest

from selective_search.region import BBox, Region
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


def _region(
    region_id: int,
    size: int,
    box: tuple[int, int, int, int],
    color: np.ndarray | None = None,
    texture: np.ndarray | None = None,
) -> Region:
    return Region(
        id=region_id,
        size=size,
        bbox=BBox(*box),
        color_hist=color,
        texture_hist=texture,
    )


def _uniform(dimension: int) -> np.ndarray:
    return np.full(dimension, 1.0 / dimension, dtype=np.float32)


def _one_hot(dimension: int, index: int) -> np.ndarray:
    histogram = np.zeros(dimension, dtype=np.float32)
    histogram[index] = 1.0
    return histogram


# ----------------------------------------------------------------------
# Histogram intersection
# ----------------------------------------------------------------------


def test_histogram_intersection_hand_derived() -> None:
    a = np.array([0.5, 0.5, 0.0], dtype=np.float32)
    b = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    # min -> [0.25, 0.5, 0.0]
    assert histogram_intersection(a, b) == pytest.approx(0.75)


def test_histogram_intersection_is_symmetric_and_bounded() -> None:
    rng = np.random.default_rng(0)
    a = rng.random(20).astype(np.float32)
    a /= a.sum()
    b = rng.random(20).astype(np.float32)
    b /= b.sum()

    assert histogram_intersection(a, b) == pytest.approx(histogram_intersection(b, a))
    assert 0.0 <= histogram_intersection(a, b) <= 1.0
    assert histogram_intersection(a, a) == pytest.approx(1.0)
    assert histogram_intersection(_one_hot(4, 0), _one_hot(4, 3)) == pytest.approx(0.0)


def test_histogram_intersection_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        histogram_intersection(np.zeros(3, dtype=np.float32), np.zeros(4, dtype=np.float32))


# ----------------------------------------------------------------------
# IJCV 2013 eq. (1) and eq. (3): colour and texture
# ----------------------------------------------------------------------


def test_color_similarity_hand_derived() -> None:
    a = _region(0, 4, (0, 0, 2, 2), color=np.array([0.5, 0.5, 0.0], dtype=np.float32))
    b = _region(1, 4, (2, 0, 4, 2), color=np.array([0.25, 0.5, 0.25], dtype=np.float32))
    assert color_similarity(a, b) == pytest.approx(0.75)
    assert color_similarity(b, a) == pytest.approx(0.75)


def test_texture_similarity_hand_derived() -> None:
    a = _region(0, 4, (0, 0, 2, 2), texture=np.array([0.2, 0.8], dtype=np.float32))
    b = _region(1, 4, (2, 0, 4, 2), texture=np.array([0.6, 0.4], dtype=np.float32))
    # min -> [0.2, 0.4]
    assert texture_similarity(a, b) == pytest.approx(0.6)


def test_identical_and_disjoint_descriptors() -> None:
    histogram = _uniform(75)
    a = _region(0, 4, (0, 0, 2, 2), color=histogram, texture=_one_hot(240, 0))
    b = _region(1, 4, (2, 0, 4, 2), color=histogram, texture=_one_hot(240, 100))

    assert color_similarity(a, b) == pytest.approx(1.0)
    assert texture_similarity(a, b) == pytest.approx(0.0)


def test_missing_descriptors_are_reported() -> None:
    a = _region(0, 4, (0, 0, 2, 2))
    b = _region(1, 4, (2, 0, 4, 2), color=_uniform(75), texture=_uniform(240))

    with pytest.raises(ValueError, match="colour histogram"):
        color_similarity(a, b)
    with pytest.raises(ValueError, match="texture histogram"):
        texture_similarity(a, b)


# ----------------------------------------------------------------------
# IJCV 2013 eq. (4): size
# ----------------------------------------------------------------------


def test_size_similarity_exact_values() -> None:
    image_area = 100
    small_a = _region(0, 5, (0, 0, 5, 1))
    small_b = _region(1, 5, (5, 0, 10, 1))
    large_a = _region(2, 40, (0, 0, 10, 4))
    large_b = _region(3, 40, (0, 4, 10, 8))

    # 1 - (5 + 5)/100
    assert size_similarity(small_a, small_b, image_area) == pytest.approx(0.9)
    # 1 - (40 + 40)/100
    assert size_similarity(large_a, large_b, image_area) == pytest.approx(0.2)
    # Small pairs score higher, so they are merged first.
    assert size_similarity(small_a, small_b, image_area) > size_similarity(
        large_a, large_b, image_area
    )


def test_size_similarity_extremes() -> None:
    image_area = 64
    whole_a = _region(0, 32, (0, 0, 8, 4))
    whole_b = _region(1, 32, (0, 4, 8, 8))
    # Two halves of the image cover everything -> 1 - 64/64 = 0.
    assert size_similarity(whole_a, whole_b, image_area) == pytest.approx(0.0)

    tiny_a = _region(2, 1, (0, 0, 1, 1))
    tiny_b = _region(3, 1, (1, 0, 2, 1))
    assert size_similarity(tiny_a, tiny_b, image_area) == pytest.approx(1.0 - 2 / 64)


def test_size_similarity_is_symmetric_and_validated() -> None:
    a = _region(0, 7, (0, 0, 7, 1))
    b = _region(1, 3, (7, 0, 10, 1))
    assert size_similarity(a, b, 50) == pytest.approx(size_similarity(b, a, 50))
    with pytest.raises(ValueError):
        size_similarity(a, b, 0)


# ----------------------------------------------------------------------
# IJCV 2013 eq. (5): fill
# ----------------------------------------------------------------------


def test_fill_similarity_case_a_two_adjacent_compact_rectangles() -> None:
    """Two 2x2 squares side by side: their joint box is exactly filled."""
    image_area = 100
    a = _region(0, 4, (0, 0, 2, 2))
    b = _region(1, 4, (2, 0, 4, 2))
    # BB = [0,0,4,2) -> area 8; uncovered = 8 - 4 - 4 = 0
    assert a.bbox.union(b.bbox).area == 8
    assert fill_similarity(a, b, image_area) == pytest.approx(1.0)


def test_fill_similarity_case_b_opposite_corners() -> None:
    """Two 2x2 squares in opposite corners of a 10x10 image: mostly empty box."""
    image_area = 100
    a = _region(0, 4, (0, 0, 2, 2))
    b = _region(1, 4, (8, 8, 10, 10))
    # BB = [0,0,10,10) -> area 100; uncovered = 100 - 4 - 4 = 92
    assert a.bbox.union(b.bbox).area == 100
    assert fill_similarity(a, b, image_area) == pytest.approx(0.08)


def test_compact_pair_beats_spread_pair() -> None:
    image_area = 100
    compact_a = _region(0, 4, (0, 0, 2, 2))
    compact_b = _region(1, 4, (2, 0, 4, 2))
    spread_a = _region(2, 4, (0, 0, 2, 2))
    spread_b = _region(3, 4, (8, 8, 10, 10))

    assert fill_similarity(compact_a, compact_b, image_area) > fill_similarity(
        spread_a, spread_b, image_area
    )


def test_fill_similarity_intermediate_case() -> None:
    """An L-shaped pair leaves a known amount of the joint box uncovered."""
    image_area = 200
    a = _region(0, 6, (0, 0, 3, 2))  # 3x2 block, fully filled
    b = _region(1, 2, (3, 2, 4, 4))  # 1x2 block below-right
    # BB = [0,0,4,4) -> area 16; uncovered = 16 - 6 - 2 = 8
    assert a.bbox.union(b.bbox).area == 16
    assert fill_similarity(a, b, image_area) == pytest.approx(1.0 - 8 / 200)


def test_fill_similarity_is_symmetric_and_validated() -> None:
    a = _region(0, 4, (0, 0, 2, 2))
    b = _region(1, 4, (2, 0, 4, 2))
    assert fill_similarity(a, b, 50) == pytest.approx(fill_similarity(b, a, 50))
    with pytest.raises(ValueError):
        fill_similarity(a, b, -1)


def test_fill_uses_half_open_boxes_not_inclusive_ones() -> None:
    """A single pixel pair: the joint box of (0,0) and (1,0) has area 2, not 6."""
    a = _region(0, 1, (0, 0, 1, 1))
    b = _region(1, 1, (1, 0, 2, 1))
    assert a.bbox.union(b.bbox).area == 2
    assert fill_similarity(a, b, 10) == pytest.approx(1.0)


# ----------------------------------------------------------------------
# Strategies and the combined similarity (eq. (6))
# ----------------------------------------------------------------------


def test_strategy_metadata() -> None:
    assert IJCV2013_ALL.active_terms == ("color", "texture", "size", "fill")
    assert IJCV2013_ALL.maximum == 4.0
    assert IJCV2013_TEXTURE_SIZE_FILL.active_terms == ("texture", "size", "fill")
    assert IJCV2013_TEXTURE_SIZE_FILL.maximum == 3.0
    assert ICCV2011.active_terms == ("texture", "size")
    assert ICCV2011.maximum == 2.0
    assert ICCV2011.paper == "iccv2011"


def test_strategy_validation() -> None:
    with pytest.raises(ValueError):
        SimilarityStrategy(color=False, texture=False, size=False, fill=False)
    with pytest.raises(ValueError):
        SimilarityStrategy(paper="cvpr2020")
    with pytest.raises(ValueError, match="ICCV 2011 formulation"):
        # ICCV 2011 has no colour term; asking for one is a category error.
        SimilarityStrategy(color=True, texture=True, size=True, fill=False, paper="iccv2011")


def test_combined_similarity_term_by_term() -> None:
    """Each single-term strategy must reproduce its own term exactly."""
    image_area = 100
    color_a = np.array([0.5, 0.5, 0.0], dtype=np.float32)
    color_b = np.array([0.25, 0.5, 0.25], dtype=np.float32)
    texture_a = np.array([0.2, 0.8], dtype=np.float32)
    texture_b = np.array([0.6, 0.4], dtype=np.float32)
    a = _region(0, 4, (0, 0, 2, 2), color_a, texture_a)
    b = _region(1, 4, (2, 0, 4, 2), color_b, texture_b)

    expected = {
        "color": 0.75,
        "texture": 0.6,
        "size": 1.0 - 8 / 100,
        "fill": 1.0,
    }
    for term, value in expected.items():
        strategy = SimilarityStrategy(
            color=term == "color",
            texture=term == "texture",
            size=term == "size",
            fill=term == "fill",
        )
        assert similarity_unchecked(a, b, image_area, strategy) == pytest.approx(value)


def test_combined_similarity_is_the_unweighted_sum() -> None:
    image_area = 100
    a = _region(
        0, 4, (0, 0, 2, 2), np.array([0.5, 0.5, 0.0], dtype=np.float32),
        np.array([0.2, 0.8], dtype=np.float32),
    )
    b = _region(
        1, 4, (2, 0, 4, 2), np.array([0.25, 0.5, 0.25], dtype=np.float32),
        np.array([0.6, 0.4], dtype=np.float32),
    )

    colour_and_texture = SimilarityStrategy(color=True, texture=True, size=False, fill=False)
    assert similarity_unchecked(a, b, image_area, colour_and_texture) == pytest.approx(1.35)

    total = 0.75 + 0.6 + 0.92 + 1.0
    assert similarity_unchecked(a, b, image_area, IJCV2013_ALL) == pytest.approx(total)
    # Four terms in [0, 1] each -> the sum is in [0, 4], NOT in [0, 1].
    assert total > 1.0
    assert total <= IJCV2013_ALL.maximum


def test_combined_similarity_is_symmetric_and_finite() -> None:
    rng = np.random.default_rng(5)
    color_a, color_b = rng.random(75), rng.random(75)
    texture_a, texture_b = rng.random(240), rng.random(240)
    a = _region(
        0, 30, (0, 0, 6, 5),
        (color_a / color_a.sum()).astype(np.float32),
        (texture_a / texture_a.sum()).astype(np.float32),
    )
    b = _region(
        1, 20, (6, 0, 10, 5),
        (color_b / color_b.sum()).astype(np.float32),
        (texture_b / texture_b.sum()).astype(np.float32),
    )

    forward = similarity(a, b, 100, IJCV2013_ALL)
    backward = similarity(b, a, 100, IJCV2013_ALL)
    assert forward == pytest.approx(backward)
    assert np.isfinite(forward)
    assert 0.0 <= forward <= IJCV2013_ALL.maximum


def test_each_term_stays_in_the_unit_interval_on_real_regions() -> None:
    from segmentation.felzenszwalb import segment_image
    from selective_search.adjacency import adjacency_edges, build_adjacency
    from selective_search.color_hist import attach_color_histograms
    from selective_search.color_space import convert_color_space
    from selective_search.region import build_regions
    from selective_search.texture_hist import attach_texture_histograms

    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(24, 32, 3)).astype(np.uint8)
    label_map = segment_image(image, k=100.0, min_size=10).label_map
    color_image = convert_color_space(image, "rgb")

    regions = build_regions(label_map)
    attach_color_histograms(regions, color_image, label_map)
    attach_texture_histograms(regions, color_image, label_map)
    adjacency = build_adjacency(label_map)
    image_area = int(label_map.size)

    validate_similarity_inputs(regions, image_area, IJCV2013_ALL)
    for first, second in adjacency_edges(adjacency):
        a, b = regions[first], regions[second]
        for value in (
            color_similarity(a, b),
            texture_similarity(a, b),
            size_similarity(a, b, image_area),
            fill_similarity(a, b, image_area),
        ):
            assert 0.0 <= value <= 1.0
        assert 0.0 <= similarity_unchecked(a, b, image_area, IJCV2013_ALL) <= 4.0


# ----------------------------------------------------------------------
# ICCV 2011 vs IJCV 2013 descriptor compatibility
# ----------------------------------------------------------------------


def test_iccv_strategy_rejects_ijcv_texture_descriptors() -> None:
    """A 240-d IJCV descriptor must not be silently reused as an ICCV one."""
    a = _region(0, 4, (0, 0, 2, 2), _uniform(75), _uniform(240))
    b = _region(1, 4, (2, 0, 4, 2), _uniform(75), _uniform(240))

    with pytest.raises(ValueError, match="not a iccv2011 descriptor"):
        similarity(a, b, 100, ICCV2011)


def test_iccv_strategy_works_on_an_iccv_shaped_descriptor() -> None:
    """S = S_size + S_texture over a 24-d (8 directions x 3 channels) descriptor."""
    texture_a = np.zeros(24, dtype=np.float32)
    texture_a[:12] = 1.0 / 12.0
    texture_b = np.zeros(24, dtype=np.float32)
    texture_b[6:18] = 1.0 / 12.0
    a = _region(0, 10, (0, 0, 5, 2), texture=texture_a)
    b = _region(1, 10, (5, 0, 10, 2), texture=texture_b)

    # Overlap on bins 6..11 -> 6 * 1/12 = 0.5; size term = 1 - 20/100 = 0.8.
    assert similarity(a, b, 100, ICCV2011) == pytest.approx(0.5 + 0.8)


def test_ijcv_strategy_rejects_iccv_texture_descriptors() -> None:
    a = _region(0, 4, (0, 0, 2, 2), _uniform(75), _uniform(24))
    b = _region(1, 4, (2, 0, 4, 2), _uniform(75), _uniform(24))

    with pytest.raises(ValueError, match="not a ijcv2013 descriptor"):
        similarity(a, b, 100, IJCV2013_ALL)


# ----------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------


def test_validate_rejects_bad_regions() -> None:
    good = _region(0, 4, (0, 0, 2, 2), _uniform(75), _uniform(240))

    with pytest.raises(ValueError, match="image_area"):
        validate_similarity_inputs([good], 0, IJCV2013_ALL)
    with pytest.raises(ValueError, match="no regions"):
        validate_similarity_inputs([], 100, IJCV2013_ALL)
    with pytest.raises(ValueError, match="> image_area"):
        validate_similarity_inputs([good], 2, IJCV2013_ALL)


def test_validate_rejects_unnormalised_or_broken_histograms() -> None:
    unnormalised = _region(0, 4, (0, 0, 2, 2), np.full(75, 1.0, dtype=np.float32), _uniform(240))
    with pytest.raises(ValueError, match="not L1-normalised"):
        validate_similarity_inputs([unnormalised], 100, IJCV2013_ALL)

    with_nan = _uniform(75).copy()
    with_nan[0] = np.nan
    nan_region = _region(1, 4, (0, 0, 2, 2), with_nan, _uniform(240))
    with pytest.raises(ValueError, match="non-finite"):
        validate_similarity_inputs([nan_region], 100, IJCV2013_ALL)

    negative = _uniform(75).copy()
    negative[0] = -0.5
    negative[1] += 0.5
    negative_region = _region(2, 4, (0, 0, 2, 2), negative, _uniform(240))
    with pytest.raises(ValueError, match="negative"):
        validate_similarity_inputs([negative_region], 100, IJCV2013_ALL)

    missing = _region(3, 4, (0, 0, 2, 2), None, _uniform(240))
    with pytest.raises(ValueError, match="no color_hist"):
        validate_similarity_inputs([missing], 100, IJCV2013_ALL)


def test_validate_rejects_inconsistent_descriptor_lengths() -> None:
    a = _region(0, 4, (0, 0, 2, 2), _uniform(75), _uniform(240))
    b = _region(1, 4, (2, 0, 4, 2), _uniform(25), _uniform(240))
    with pytest.raises(ValueError, match="other regions have"):
        validate_similarity_inputs([a, b], 100, IJCV2013_ALL)


def test_validate_accepts_a_region_dict() -> None:
    regions = {
        0: _region(0, 4, (0, 0, 2, 2), _uniform(75), _uniform(240)),
        1: _region(1, 4, (2, 0, 4, 2), _uniform(75), _uniform(240)),
    }
    validate_similarity_inputs(regions, 100, IJCV2013_ALL)


def test_unchecked_path_skips_unused_descriptors() -> None:
    """A size-only strategy must not require histograms at all."""
    a = _region(0, 4, (0, 0, 2, 2))
    b = _region(1, 4, (2, 0, 4, 2))
    size_only = SimilarityStrategy(color=False, texture=False, size=True, fill=False)

    assert similarity_unchecked(a, b, 100, size_only) == pytest.approx(0.92)
    assert similarity(a, b, 100, size_only) == pytest.approx(0.92)
