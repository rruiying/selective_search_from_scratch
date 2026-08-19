"""Tests for the Phase 3 regional colour histogram (IJCV 2013, Section 3.2).

Every expectation is derived by hand: with 25 bins over the fixed range
``[0, 256)`` the bin width is ``256/25 = 10.24``, so a channel value ``v`` lands
in bin ``floor(v / 10.24)`` -- e.g. 0 -> bin 0, 100 -> bin 9, 255 -> bin 24.
"""

from __future__ import annotations

import numpy as np
import pytest

from selective_search.color_hist import (
    COLOR_HISTOGRAM_BINS,
    attach_color_histograms,
    color_histogram_dimension,
    compute_color_histograms,
)
from selective_search.histogram import merge_histograms
from selective_search.region import build_regions


def _bin_of(value: float, bins: int = COLOR_HISTOGRAM_BINS) -> int:
    return int(np.floor(value * bins / 256.0))


def test_paper_constants() -> None:
    """IJCV 2013 Section 3.2: 25 bins per channel, n = 75 for three channels."""
    assert COLOR_HISTOGRAM_BINS == 25
    assert color_histogram_dimension(3) == 75
    assert color_histogram_dimension(1) == 25


def test_single_colour_single_region_puts_all_mass_in_one_bin_per_channel() -> None:
    image = np.zeros((4, 4, 3), dtype=np.float32)
    image[..., 0] = 0.0  # bin 0
    image[..., 1] = 100.0  # bin 9
    image[..., 2] = 255.0  # bin 24
    label_map = np.zeros((4, 4), dtype=np.int32)

    histograms = compute_color_histograms(image, label_map)
    histogram = histograms[0]

    assert histogram.shape == (75,)
    expected = np.zeros(75, dtype=np.float32)
    expected[0 * 25 + _bin_of(0.0)] = 1 / 3
    expected[1 * 25 + _bin_of(100.0)] = 1 / 3
    expected[2 * 25 + _bin_of(255.0)] = 1 / 3
    assert np.allclose(histogram, expected)
    assert histogram.sum() == pytest.approx(1.0)


def test_two_regions_with_distinct_colours() -> None:
    """Left half black, right half white, split into two regions."""
    image = np.zeros((2, 4, 3), dtype=np.float32)
    image[:, 2:] = 255.0
    label_map = np.array([[0, 0, 1, 1], [0, 0, 1, 1]], dtype=np.int32)

    histograms = compute_color_histograms(image, label_map)

    for channel in range(3):
        assert histograms[0][channel * 25 + 0] == pytest.approx(1 / 3)
        assert histograms[1][channel * 25 + 24] == pytest.approx(1 / 3)
    # Disjoint support: the two regions share no bin.
    assert np.all(histograms[0] * histograms[1] == 0)


def test_mixed_region_splits_mass_between_bins() -> None:
    """A single-channel region with two values gets proportional bin mass."""
    image = np.array([[0.0, 0.0, 0.0, 255.0]], dtype=np.float32)[:, :, np.newaxis]
    label_map = np.zeros((1, 4), dtype=np.int32)

    histogram = compute_color_histograms(image, label_map)[0]
    assert histogram.shape == (25,)
    assert histogram[0] == pytest.approx(3 / 4)
    assert histogram[24] == pytest.approx(1 / 4)


def test_histograms_are_l1_normalised_on_a_real_segmentation() -> None:
    from segmentation.felzenszwalb import segment_image
    from selective_search.color_space import convert_color_space

    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(24, 32, 3)).astype(np.uint8)
    label_map = segment_image(image, k=100.0, min_size=10).label_map
    color_image = convert_color_space(image, "lab")

    histograms = compute_color_histograms(color_image, label_map)
    assert len(histograms) == int(label_map.max()) + 1
    for histogram in histograms.values():
        assert histogram.shape == (75,)
        assert histogram.dtype == np.float32
        assert histogram.sum() == pytest.approx(1.0, abs=1e-5)
        assert np.all(histogram >= 0.0)


def test_dimension_follows_the_active_colour_space() -> None:
    from selective_search.color_space import convert_color_space

    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, size=(6, 6, 3)).astype(np.uint8)
    label_map = np.zeros((6, 6), dtype=np.int32)

    assert compute_color_histograms(convert_color_space(image, "rgb"), label_map)[0].shape == (75,)
    assert compute_color_histograms(convert_color_space(image, "hue"), label_map)[0].shape == (25,)
    assert compute_color_histograms(
        convert_color_space(image, "intensity"), label_map
    )[0].shape == (25,)


def test_non_contiguous_region_ids_are_preserved() -> None:
    image = np.zeros((2, 3, 3), dtype=np.float32)
    label_map = np.array([[2, 2, 7], [2, 9, 7]], dtype=np.int32)

    histograms = compute_color_histograms(image, label_map)
    assert sorted(histograms) == [2, 7, 9]
    for histogram in histograms.values():
        assert histogram.sum() == pytest.approx(1.0)


def test_custom_bin_count() -> None:
    image = np.full((2, 2, 3), 200.0, dtype=np.float32)
    label_map = np.zeros((2, 2), dtype=np.int32)

    histogram = compute_color_histograms(image, label_map, bins=4)[0]
    assert histogram.shape == (12,)
    # 200 / (256/4) = 3.125 -> bin 3 of every channel.
    for channel in range(3):
        assert histogram[channel * 4 + 3] == pytest.approx(1 / 3)


def test_merged_histogram_matches_the_histogram_of_the_union() -> None:
    """IJCV 2013 eq. (2) must reproduce the from-pixels histogram exactly."""
    rng = np.random.default_rng(7)
    image = rng.integers(0, 256, size=(8, 8, 3)).astype(np.float32)
    label_map = np.zeros((8, 8), dtype=np.int32)
    label_map[:3] = 0
    label_map[3:] = 1

    regions = build_regions(label_map)
    histograms = compute_color_histograms(image, label_map)

    merged = merge_histograms(
        histograms[0], regions[0].size, histograms[1], regions[1].size
    )
    union_histogram = compute_color_histograms(image, np.zeros_like(label_map))[0]

    assert np.allclose(merged, union_histogram, atol=1e-6)
    assert merged.sum() == pytest.approx(1.0, abs=1e-5)


def test_merge_is_order_independent_and_validated() -> None:
    rng = np.random.default_rng(3)
    histogram_a = rng.random(75).astype(np.float32)
    histogram_a /= histogram_a.sum()
    histogram_b = rng.random(75).astype(np.float32)
    histogram_b /= histogram_b.sum()

    forward = merge_histograms(histogram_a, 30, histogram_b, 70)
    backward = merge_histograms(histogram_b, 70, histogram_a, 30)
    assert np.allclose(forward, backward)

    with pytest.raises(ValueError):
        merge_histograms(histogram_a, 0, histogram_b, 70)
    with pytest.raises(ValueError):
        merge_histograms(histogram_a, 10, histogram_b[:10], 70)


def test_attach_populates_regions_without_touching_geometry() -> None:
    image = np.full((4, 4, 3), 128.0, dtype=np.float32)
    label_map = np.zeros((4, 4), dtype=np.int32)
    label_map[2:] = 1

    regions = build_regions(label_map)
    geometry_before = {rid: (r.size, r.bbox.as_tuple()) for rid, r in regions.items()}

    returned = attach_color_histograms(regions, image, label_map)
    assert returned is regions
    for region_id, region in regions.items():
        assert region.color_hist is not None
        assert region.color_hist.shape == (75,)
        assert region.texture_hist is None  # Phase 3's other descriptor, set separately
        assert (region.size, region.bbox.as_tuple()) == geometry_before[region_id]


def test_attach_rejects_mismatched_regions() -> None:
    image = np.zeros((2, 2, 3), dtype=np.float32)
    label_map = np.zeros((2, 2), dtype=np.int32)
    regions = build_regions(np.array([[0, 1], [0, 1]], dtype=np.int32))

    with pytest.raises(ValueError):
        attach_color_histograms(regions, image, label_map)


def test_input_validation() -> None:
    image = np.zeros((3, 3, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        compute_color_histograms(image, np.zeros((4, 4), dtype=np.int32))
    with pytest.raises(ValueError):
        compute_color_histograms(image, np.zeros((3, 3), dtype=np.int32), bins=0)
    with pytest.raises(ValueError):
        compute_color_histograms(np.zeros((3, 3, 3, 2)), np.zeros((3, 3), dtype=np.int32))
