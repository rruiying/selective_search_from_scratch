"""Tests for the Phase 3 regional texture histogram (IJCV 2013, Section 3.2).

The oriented responses are hand-derivable: a first-order Gaussian derivative
applied to a ramp of slope ``a`` returns ``a``, and the response at orientation
``phi`` is ``a_x cos(phi) + a_y sin(phi)`` by steerability.  The tests check the
responses at that level (where exact values exist) and then the histogram
contract on top of them.
"""

from __future__ import annotations

import numpy as np
import pytest

from selective_search.histogram import merge_histograms
from selective_search.region import build_regions
from selective_search.texture_hist import (
    TEXTURE_BINS_PER_ORIENTATION,
    TEXTURE_ORIENTATIONS,
    TEXTURE_SIGMA,
    attach_texture_histograms,
    compute_texture_histograms,
    gaussian_derivative_kernels,
    oriented_gaussian_derivatives,
    texture_histogram_dimension,
)

RADIUS = 4  # ceil(4 * sigma) for sigma = 1


def _x_ramp(slope: float, height: int = 9, width: int = 21) -> np.ndarray:
    return np.tile(np.arange(width, dtype=np.float32) * slope, (height, 1))[:, :, np.newaxis]


def _y_ramp(slope: float, height: int = 21, width: int = 9) -> np.ndarray:
    return np.tile(np.arange(height, dtype=np.float32)[:, None] * slope, (1, width))[
        :, :, np.newaxis
    ]


# ----------------------------------------------------------------------
# Paper constants and dimensionality
# ----------------------------------------------------------------------


def test_paper_constants_and_dimension() -> None:
    """IJCV 2013 Section 3.2: 8 orientations, 10 bins each, sigma = 1, n = 240."""
    assert TEXTURE_ORIENTATIONS == 8
    assert TEXTURE_BINS_PER_ORIENTATION == 10
    assert TEXTURE_SIGMA == 1.0
    assert texture_histogram_dimension(3) == 240
    assert texture_histogram_dimension(1) == 80


# ----------------------------------------------------------------------
# Gaussian derivative kernels and oriented responses
# ----------------------------------------------------------------------


def test_kernel_properties() -> None:
    smoothing, derivative = gaussian_derivative_kernels(sigma=1.0)
    assert smoothing.shape == derivative.shape == (2 * RADIUS + 1,)
    assert smoothing.sum() == pytest.approx(1.0)
    # A derivative kernel has zero DC response and is antisymmetric.
    assert derivative.sum() == pytest.approx(0.0, abs=1e-12)
    assert np.allclose(derivative, -derivative[::-1])
    # Normalisation: sum(u * d(u)) == 1 makes the response to a unit ramp be 1.
    offsets = np.arange(-RADIUS, RADIUS + 1)
    assert float((offsets * derivative).sum()) == pytest.approx(1.0, abs=1e-3)


def test_response_to_a_horizontal_ramp_is_the_slope() -> None:
    """I(x) = 3x -> dI/dx = 3, dI/dy = 0, so R_phi = 3 cos(phi)."""
    responses = oriented_gaussian_derivatives(_x_ramp(3.0))
    assert responses.shape == (9, 21, 1, 8)

    centre = responses[4, 10, 0, :]
    angles = np.deg2rad(np.arange(8) * 45.0)
    assert np.allclose(centre, 3.0 * np.cos(angles), atol=1e-3)


def test_response_to_a_vertical_ramp_is_the_slope_in_y() -> None:
    """I(y) = 2y -> R_phi = 2 sin(phi); phi is measured from +x towards +y."""
    responses = oriented_gaussian_derivatives(_y_ramp(2.0))
    centre = responses[10, 4, 0, :]
    angles = np.deg2rad(np.arange(8) * 45.0)
    assert np.allclose(centre, 2.0 * np.sin(angles), atol=1e-3)


def test_diagonal_ramp_peaks_at_45_degrees() -> None:
    """I = x + y -> the strongest oriented response is at phi = 45 deg, value sqrt(2)."""
    height, width = 15, 15
    diagonal = np.add.outer(
        np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32)
    )[:, :, np.newaxis]
    centre = oriented_gaussian_derivatives(diagonal)[7, 7, 0, :]

    assert int(np.argmax(centre)) == 1  # index 1 == 45 degrees
    assert centre[1] == pytest.approx(np.sqrt(2.0), abs=1e-3)
    assert centre[3] == pytest.approx(0.0, abs=1e-3)  # 135 deg is orthogonal to the gradient


def test_constant_image_has_zero_response() -> None:
    responses = oriented_gaussian_derivatives(np.full((7, 7, 3), 42.0, dtype=np.float32))
    assert np.allclose(responses, 0.0, atol=1e-6)


def test_vertical_edge_responds_along_x_not_y() -> None:
    image = np.zeros((11, 11), dtype=np.float32)
    image[:, 6:] = 255.0
    responses = oriented_gaussian_derivatives(image[:, :, np.newaxis])

    along_x = np.abs(responses[RADIUS:-RADIUS, RADIUS:-RADIUS, 0, 0]).max()
    along_y = np.abs(responses[RADIUS:-RADIUS, RADIUS:-RADIUS, 0, 2]).max()
    assert along_x > 50.0
    assert along_y == pytest.approx(0.0, abs=1e-3)


def test_steering_equals_explicitly_rotated_gaussian_derivative_kernels() -> None:
    """Freeman & Adelson steerability, checked against literal rotated 2-D kernels.

    This stands in for a comparison against the reference implementation, whose
    texture code ships only as an obfuscated MATLAB P-file.
    """
    rng = np.random.default_rng(0)
    image = rng.uniform(0, 255, size=(21, 21)).astype(np.float32)
    offsets = np.arange(-RADIUS, RADIUS + 1)
    gaussian_2d = np.exp(-0.5 * (offsets[None, :] ** 2 + offsets[:, None] ** 2))
    gaussian_2d /= gaussian_2d.sum()

    steered = oriented_gaussian_derivatives(image[:, :, np.newaxis])
    for index, phi in enumerate(np.deg2rad(np.arange(8) * 45.0)):
        kernel = (
            offsets[None, :] * np.cos(phi) + offsets[:, None] * np.sin(phi)
        ) * gaussian_2d
        direct = np.zeros_like(image, dtype=np.float64)
        for dy in range(-RADIUS, RADIUS + 1):
            for dx in range(-RADIUS, RADIUS + 1):
                direct[RADIUS:-RADIUS, RADIUS:-RADIUS] += kernel[dy + RADIUS, dx + RADIUS] * image[
                    RADIUS + dy : image.shape[0] - RADIUS + dy,
                    RADIUS + dx : image.shape[1] - RADIUS + dx,
                ]
        interior_direct = direct[RADIUS:-RADIUS, RADIUS:-RADIUS]
        interior_steered = steered[RADIUS:-RADIUS, RADIUS:-RADIUS, 0, index]
        assert np.allclose(interior_direct, interior_steered, atol=1e-4)


# ----------------------------------------------------------------------
# Histogram contract
# ----------------------------------------------------------------------


def test_constant_image_puts_every_plane_in_bin_zero() -> None:
    """24 planes (3 channels x 8 orientations), all responses equal -> bin 0 each."""
    image = np.full((6, 6, 3), 100.0, dtype=np.float32)
    histogram = compute_texture_histograms(image, np.zeros((6, 6), dtype=np.int32))[0]

    assert histogram.shape == (240,)
    non_zero = np.flatnonzero(histogram)
    assert non_zero.tolist() == list(range(0, 240, 10))  # bin 0 of each of the 24 planes
    assert np.allclose(histogram[non_zero], 1 / 24)
    assert histogram.sum() == pytest.approx(1.0)
    assert not np.any(np.isnan(histogram))


def test_each_plane_carries_equal_mass() -> None:
    """Every pixel contributes one count per (channel, orientation) plane."""
    rng = np.random.default_rng(2)
    image = rng.integers(0, 256, size=(12, 12, 3)).astype(np.float32)
    label_map = np.zeros((12, 12), dtype=np.int32)
    label_map[6:] = 1

    for histogram in compute_texture_histograms(image, label_map).values():
        plane_masses = histogram.reshape(24, 10).sum(axis=1)
        assert np.allclose(plane_masses, 1 / 24, atol=1e-6)


def test_normalisation_and_dtype_on_a_real_segmentation() -> None:
    from segmentation.felzenszwalb import segment_image
    from selective_search.color_space import convert_color_space

    rng = np.random.default_rng(4)
    image = rng.integers(0, 256, size=(24, 28, 3)).astype(np.uint8)
    label_map = segment_image(image, k=100.0, min_size=10).label_map
    color_image = convert_color_space(image, "hsv")

    histograms = compute_texture_histograms(color_image, label_map)
    assert len(histograms) == int(label_map.max()) + 1
    for histogram in histograms.values():
        assert histogram.shape == (240,)
        assert histogram.dtype == np.float32
        assert histogram.sum() == pytest.approx(1.0, abs=1e-5)
        assert np.all(histogram >= 0.0)


def test_dimension_follows_channels_and_parameters() -> None:
    image = np.zeros((8, 8, 1), dtype=np.float32)
    label_map = np.zeros((8, 8), dtype=np.int32)

    assert compute_texture_histograms(image, label_map)[0].shape == (80,)
    assert compute_texture_histograms(image, label_map, orientations=4, bins=5)[0].shape == (20,)


def test_transposing_the_image_reflects_the_orientation_planes() -> None:
    """Transposing swaps x and y, so R_phi(I^T) == R_(90-phi)(I).

    With eight orientations at 45 deg steps that is the exact index reflection
    ``k -> (2 - k) mod 8``.  The bin edges also transpose with the responses, so
    the per-plane histograms must match bit for bit, not just approximately.
    """
    rng = np.random.default_rng(5)
    image = rng.integers(0, 256, size=(16, 16)).astype(np.float32)[:, :, np.newaxis]
    label_map = np.zeros((16, 16), dtype=np.int32)

    planes = compute_texture_histograms(image, label_map)[0].reshape(8, 10)
    transposed_planes = compute_texture_histograms(
        np.transpose(image, (1, 0, 2)), label_map
    )[0].reshape(8, 10)

    for orientation in range(8):
        expected = planes[(2 - orientation) % 8]
        assert np.array_equal(transposed_planes[orientation], expected)


def test_two_regions_with_different_texture_differ() -> None:
    """A flat half and a striped half must not produce the same descriptor.

    Note the flat region's responses are not *exactly* zero everywhere: the
    Gaussian derivative has a radius of 4 pixels, so the boundary bleeds a few
    columns into the flat region.  The robust statement is that the flat
    region's histogram is far more concentrated than the striped one's.
    """
    image = np.zeros((12, 24, 1), dtype=np.float32)
    image[:, 12:] = np.tile(np.array([0.0, 255.0] * 6, dtype=np.float32), (12, 1))[:, :, None]
    label_map = np.zeros((12, 24), dtype=np.int32)
    label_map[:, 12:] = 1

    histograms = compute_texture_histograms(image, label_map)
    assert not np.allclose(histograms[0], histograms[1])
    assert histograms[0].max() > histograms[1].max()
    assert np.count_nonzero(histograms[0]) < np.count_nonzero(histograms[1])


def test_results_are_deterministic() -> None:
    rng = np.random.default_rng(9)
    image = rng.integers(0, 256, size=(10, 10, 3)).astype(np.float32)
    label_map = np.zeros((10, 10), dtype=np.int32)

    first = compute_texture_histograms(image, label_map)[0]
    second = compute_texture_histograms(image, label_map)[0]
    assert np.array_equal(first, second)


def test_non_contiguous_region_ids_are_preserved() -> None:
    image = np.zeros((2, 3, 3), dtype=np.float32)
    label_map = np.array([[2, 2, 7], [2, 9, 7]], dtype=np.int32)

    histograms = compute_texture_histograms(image, label_map)
    assert sorted(histograms) == [2, 7, 9]


def test_merged_histogram_matches_the_histogram_of_the_union() -> None:
    """IJCV 2013 eq. (2) applies to texture "in the same way" as to colour.

    The bin edges come from the whole-image response range, so they are identical
    for both children and for the union -- which is exactly why the weighted
    merge is exact here.
    """
    rng = np.random.default_rng(11)
    image = rng.integers(0, 256, size=(10, 10, 3)).astype(np.float32)
    label_map = np.zeros((10, 10), dtype=np.int32)
    label_map[4:] = 1

    regions = build_regions(label_map)
    histograms = compute_texture_histograms(image, label_map)
    merged = merge_histograms(
        histograms[0], regions[0].size, histograms[1], regions[1].size
    )
    union_histogram = compute_texture_histograms(image, np.zeros_like(label_map))[0]

    assert np.allclose(merged, union_histogram, atol=1e-6)


def test_attach_populates_regions_without_touching_geometry() -> None:
    rng = np.random.default_rng(13)
    image = rng.integers(0, 256, size=(8, 8, 3)).astype(np.float32)
    label_map = np.zeros((8, 8), dtype=np.int32)
    label_map[4:] = 1

    regions = build_regions(label_map)
    geometry_before = {rid: (r.size, r.bbox.as_tuple()) for rid, r in regions.items()}

    returned = attach_texture_histograms(regions, image, label_map)
    assert returned is regions
    for region_id, region in regions.items():
        assert region.texture_hist is not None
        assert region.texture_hist.shape == (240,)
        assert (region.size, region.bbox.as_tuple()) == geometry_before[region_id]


def test_input_validation() -> None:
    image = np.zeros((4, 4, 3), dtype=np.float32)
    with pytest.raises(ValueError):
        compute_texture_histograms(image, np.zeros((5, 5), dtype=np.int32))
    with pytest.raises(ValueError):
        compute_texture_histograms(image, np.zeros((4, 4), dtype=np.int32), bins=0)
    with pytest.raises(ValueError):
        compute_texture_histograms(image, np.zeros((4, 4), dtype=np.int32), orientations=0)
    with pytest.raises(ValueError):
        oriented_gaussian_derivatives(image, sigma=0.0)
