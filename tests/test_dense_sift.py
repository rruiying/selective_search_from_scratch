"""Tests for dense SIFT (Lowe, IJCV 2004, Section 6.1).

Source-derived layout used throughout:

* "a 4x4 array of histograms with 8 orientation bins in each. Therefore, the
  experiments in this paper use a 4x4x8 = 128 element feature vector"
* "4x4 descriptors computed from a 16x16 sample array"
* "normalized to unit length [...] thresholding the values in the unit feature
  vector to each be no larger than 0.2, and then renormalizing to unit length"
"""

from __future__ import annotations

import numpy as np
import pytest

from recognition.dense_sift import (
    SIFT_CLIP_VALUE,
    SIFT_DESCRIPTOR_DIMENSION,
    SIFT_ORIENTATION_BINS,
    SIFT_SPATIAL_CELLS,
    SIFT_SUPPORT_SIZE,
    DenseDescriptorSet,
    dense_sampling_grid,
    extract_dense_sift,
    image_gradients,
    normalize_sift_descriptors,
)


def _x_ramp(size: int = 32, slope: float = 3.0) -> np.ndarray:
    return np.tile(np.arange(size, dtype=np.float64) * slope, (size, 1))


def _y_ramp(size: int = 32, slope: float = 3.0) -> np.ndarray:
    return np.tile((np.arange(size, dtype=np.float64) * slope)[:, None], (1, size))


# ----------------------------------------------------------------------
# Dimensions, straight from Lowe Section 6.1
# ----------------------------------------------------------------------


def test_descriptor_layout_matches_the_paper() -> None:
    """4x4 spatial cells x 8 orientation bins = 128, over a 16x16 sample array."""
    assert SIFT_SPATIAL_CELLS == 4
    assert SIFT_ORIENTATION_BINS == 8
    assert SIFT_SUPPORT_SIZE == 16
    assert SIFT_CLIP_VALUE == 0.2
    assert SIFT_DESCRIPTOR_DIMENSION == 4 * 4 * 8 == 128


def test_extracted_descriptor_dimension_is_128() -> None:
    rng = np.random.default_rng(0)
    channel = rng.uniform(0, 255, size=(32, 32))
    result = extract_dense_sift(channel, step=8)
    assert result.descriptors.shape[1] == 128
    assert result.dimension == 128
    assert result.descriptors.dtype == np.float32
    assert result.positions.dtype == np.float32


def test_non_paper_layouts_change_the_dimension_accordingly() -> None:
    """D = cells^2 * orientation_bins, so the 128 is not hard-coded anywhere."""
    channel = np.zeros((16, 16))
    assert extract_dense_sift(channel, cells=2, orientation_bins=4).dimension == 2 * 2 * 4
    assert extract_dense_sift(channel, cells=4, orientation_bins=16).dimension == 4 * 4 * 16


# ----------------------------------------------------------------------
# Gradients and orientation convention
# ----------------------------------------------------------------------


def test_gradient_of_a_horizontal_ramp_points_along_plus_x() -> None:
    magnitude, orientation = image_gradients(_x_ramp(slope=2.0))
    # numpy.gradient gives the derivative per unit index: 2.0 for this ramp.
    assert magnitude[10, 10] == pytest.approx(2.0)
    assert orientation[10, 10] == pytest.approx(0.0)


def test_gradient_of_a_vertical_ramp_points_along_plus_y() -> None:
    magnitude, orientation = image_gradients(_y_ramp(slope=2.0))
    assert magnitude[10, 10] == pytest.approx(2.0)
    assert orientation[10, 10] == pytest.approx(np.pi / 2)


def test_orientation_spans_the_full_circle_not_half() -> None:
    """SIFT bins cover 360 degrees, so opposite edges land in opposite bins."""
    rising = np.tile(np.arange(20, dtype=np.float64), (20, 1))
    falling = rising[:, ::-1].copy()
    _, rising_orientation = image_gradients(rising)
    _, falling_orientation = image_gradients(falling)
    assert rising_orientation[10, 10] == pytest.approx(0.0)
    assert falling_orientation[10, 10] == pytest.approx(np.pi)


def test_constant_image_has_zero_gradient() -> None:
    magnitude, _ = image_gradients(np.full((10, 10), 42.0))
    assert np.allclose(magnitude, 0.0)


# ----------------------------------------------------------------------
# Sampling grid
# ----------------------------------------------------------------------


def test_sampling_grid_hand_calculated() -> None:
    """20x24 array, 16x16 support, step 4:

    x0 in {0, 4, 8} (24 - 16 = 8), y0 in {0, 4} (20 - 16 = 4) -> K = 3 * 2 = 6.
    """
    anchors, positions = dense_sampling_grid(20, 24, support_size=16, step=4)
    assert anchors.shape == (6, 2)
    assert positions.shape == (6, 2)
    assert anchors.tolist() == [[0, 0], [4, 0], [8, 0], [0, 4], [4, 4], [8, 4]]
    # Positions are window centres: anchor + (16 - 1)/2 = anchor + 7.5, as (x, y).
    assert positions.tolist() == [
        [7.5, 7.5],
        [11.5, 7.5],
        [15.5, 7.5],
        [7.5, 11.5],
        [11.5, 11.5],
        [15.5, 11.5],
    ]


def test_sampling_grid_at_step_one_covers_every_valid_window() -> None:
    anchors, _ = dense_sampling_grid(20, 18, support_size=16, step=1)
    assert anchors.shape[0] == (20 - 16 + 1) * (18 - 16 + 1) == 5 * 3


def test_sampling_grid_exactly_fitting_support() -> None:
    anchors, positions = dense_sampling_grid(16, 16, support_size=16, step=1)
    assert anchors.tolist() == [[0, 0]]
    assert positions.tolist() == [[7.5, 7.5]]


def test_sampling_grid_of_a_too_small_array_is_empty() -> None:
    anchors, positions = dense_sampling_grid(15, 40, support_size=16, step=1)
    assert anchors.shape == (0, 2)
    assert positions.shape == (0, 2)


def test_windows_never_leave_the_array() -> None:
    anchors, _ = dense_sampling_grid(23, 19, support_size=8, step=3)
    assert np.all(anchors[:, 0] + 8 <= 19)
    assert np.all(anchors[:, 1] + 8 <= 23)


def test_invalid_grid_parameters() -> None:
    with pytest.raises(ValueError):
        dense_sampling_grid(20, 20, support_size=0, step=1)
    with pytest.raises(ValueError):
        dense_sampling_grid(20, 20, support_size=8, step=0)


# ----------------------------------------------------------------------
# Descriptor content on hand-derivable images
# ----------------------------------------------------------------------


def test_constant_image_gives_all_zero_descriptors() -> None:
    """No gradient anywhere, so every histogram entry is zero -- and not NaN."""
    result = extract_dense_sift(np.full((24, 24), 100.0), step=8)
    assert result.num_descriptors == 4
    assert np.all(result.descriptors == 0.0)
    assert not np.any(np.isnan(result.descriptors))


def test_horizontal_ramp_fills_only_the_zero_degree_bin() -> None:
    result = extract_dense_sift(_x_ramp(), step=8)
    cells = result.descriptors[0].reshape(4, 4, 8)
    per_orientation = cells.sum(axis=(0, 1))
    assert per_orientation[0] > 0
    assert np.allclose(per_orientation[1:], 0.0, atol=1e-6)


def test_vertical_ramp_fills_only_the_ninety_degree_bin() -> None:
    """Bin index 2 is centred at 2 * 360/8 = 90 degrees."""
    result = extract_dense_sift(_y_ramp(), step=8)
    per_orientation = result.descriptors[0].reshape(4, 4, 8).sum(axis=(0, 1))
    assert per_orientation[2] > 0
    assert np.allclose(np.delete(per_orientation, 2), 0.0, atol=1e-6)


def test_diagonal_ramp_fills_the_forty_five_degree_bin() -> None:
    size = 32
    diagonal = np.add.outer(np.arange(size, dtype=np.float64), np.arange(size, dtype=np.float64))
    result = extract_dense_sift(diagonal, step=8)
    per_orientation = result.descriptors[0].reshape(4, 4, 8).sum(axis=(0, 1))
    assert per_orientation[1] > 0  # bin 1 == 45 degrees
    assert np.allclose(np.delete(per_orientation, 1), 0.0, atol=1e-6)


def test_orientation_mass_splits_between_two_bins_for_an_intermediate_angle() -> None:
    """A gradient at 22.5 degrees must be shared equally by bins 0 and 1."""
    size = 32
    # I(x, y) = x + y * tan(22.5 deg) -> gradient direction 22.5 degrees.
    slope = np.tan(np.deg2rad(22.5))
    image = np.add.outer(
        np.arange(size, dtype=np.float64) * slope, np.arange(size, dtype=np.float64)
    )
    result = extract_dense_sift(image, step=8)
    per_orientation = result.descriptors[0].reshape(4, 4, 8).sum(axis=(0, 1))
    assert per_orientation[0] == pytest.approx(per_orientation[1], rel=1e-3)
    assert np.allclose(per_orientation[2:], 0.0, atol=1e-6)


def test_a_localised_edge_only_lights_up_the_cells_that_contain_it() -> None:
    """A vertical edge in the left half of the window leaves the right cells empty."""
    image = np.zeros((16, 16))
    image[:, :5] = 255.0  # step at columns 4/5, i.e. inside spatial cell column 1
    result = extract_dense_sift(image, step=1)
    assert result.num_descriptors == 1
    cells = result.descriptors[0].reshape(4, 4, 8)
    per_column_cell = cells.sum(axis=(0, 2))
    assert per_column_cell[0] > 0 and per_column_cell[1] > 0
    assert np.allclose(per_column_cell[3], 0.0, atol=1e-8)


def test_descriptor_is_invariant_to_channel_scaling() -> None:
    """Contrast changes cancel through the unit-length normalisation."""
    rng = np.random.default_rng(3)
    channel = rng.uniform(0, 255, size=(24, 24))
    base = extract_dense_sift(channel, step=8).descriptors
    scaled = extract_dense_sift(channel * 3.7, step=8).descriptors
    assert np.allclose(base, scaled, atol=1e-5)


def test_descriptor_is_invariant_to_a_brightness_offset() -> None:
    """Gradients come from pixel differences, so a constant offset drops out."""
    rng = np.random.default_rng(4)
    channel = rng.uniform(0, 200, size=(24, 24))
    base = extract_dense_sift(channel, step=8).descriptors
    shifted = extract_dense_sift(channel + 40.0, step=8).descriptors
    assert np.allclose(base, shifted, atol=1e-6)


# ----------------------------------------------------------------------
# Normalisation
# ----------------------------------------------------------------------


def test_normalisation_is_l2_then_clip_then_l2() -> None:
    """Hand-worked example, following Lowe's three steps exactly."""
    raw = np.array([[3.0, 4.0, 0.0, 0.0]])
    normalized = normalize_sift_descriptors(raw, clip_value=0.5)

    unit = np.array([0.6, 0.8, 0.0, 0.0])  # step 1: divide by ||v|| = 5
    clipped = np.minimum(unit, 0.5)  # step 2: [0.5, 0.5, 0, 0]
    expected = clipped / np.linalg.norm(clipped)  # step 3: [0.7071, 0.7071, 0, 0]
    assert np.allclose(normalized[0], expected)
    assert np.linalg.norm(normalized[0]) == pytest.approx(1.0)


def test_clipping_actually_bites_at_the_paper_value() -> None:
    """A spiky vector: after the 0.2 cap and renormalisation, mass is spread."""
    raw = np.zeros((1, 128))
    raw[0, 0] = 10.0
    raw[0, 1:6] = 1.0
    normalized = normalize_sift_descriptors(raw, clip_value=SIFT_CLIP_VALUE)

    assert normalized[0, 0] < 10.0 * normalized[0, 1]  # the spike was cut down
    assert np.linalg.norm(normalized[0]) == pytest.approx(1.0)
    # After renormalisation entries may exceed 0.2 again -- that is Lowe's
    # procedure, which renormalises *after* clipping and does not clip twice.
    assert normalized[0, 0] > SIFT_CLIP_VALUE


def test_normalisation_leaves_unit_norm_when_nothing_is_clipped() -> None:
    raw = np.ones((1, 128))
    normalized = normalize_sift_descriptors(raw)
    assert np.allclose(normalized, 1.0 / np.sqrt(128))
    assert np.linalg.norm(normalized[0]) == pytest.approx(1.0)


def test_zero_vector_stays_zero_rather_than_nan() -> None:
    normalized = normalize_sift_descriptors(np.zeros((2, 128)))
    assert np.all(normalized == 0.0)
    assert not np.any(np.isnan(normalized))


def test_every_extracted_descriptor_has_unit_norm_or_is_zero() -> None:
    rng = np.random.default_rng(5)
    channel = rng.uniform(0, 255, size=(40, 40))
    descriptors = extract_dense_sift(channel, step=4).descriptors
    norms = np.linalg.norm(descriptors, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_normalisation_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        normalize_sift_descriptors(np.ones((1, 4)), clip_value=0.0)
    with pytest.raises(ValueError):
        normalize_sift_descriptors(np.ones(4))


# ----------------------------------------------------------------------
# Result object and small inputs
# ----------------------------------------------------------------------


def test_small_channel_gives_empty_but_well_formed_output() -> None:
    result = extract_dense_sift(np.zeros((10, 40)), step=1)
    assert result.num_descriptors == 0
    assert result.descriptors.shape == (0, 128)
    assert result.positions.shape == (0, 2)
    assert result.descriptor_type == "sift"


def test_result_metadata() -> None:
    result = extract_dense_sift(np.zeros((32, 32)), step=4, sigma=1.2)
    assert result.support_size == 16
    assert result.step == 4
    assert result.sigma == 1.2
    assert result.scales is None
    assert "sift" in result.describe()


def test_result_rejects_inconsistent_arrays() -> None:
    with pytest.raises(ValueError):
        DenseDescriptorSet(
            descriptors=np.zeros((3, 128), dtype=np.float32),
            positions=np.zeros((2, 2), dtype=np.float32),
            descriptor_type="sift",
            support_size=16,
            step=1,
        )
    with pytest.raises(ValueError):
        DenseDescriptorSet(
            descriptors=np.zeros((3, 128), dtype=np.float32),
            positions=np.zeros((3, 3), dtype=np.float32),
            descriptor_type="sift",
            support_size=16,
            step=1,
        )


def test_extraction_is_deterministic() -> None:
    rng = np.random.default_rng(9)
    channel = rng.uniform(0, 255, size=(32, 32))
    first = extract_dense_sift(channel, step=4).descriptors
    second = extract_dense_sift(channel, step=4).descriptors
    assert np.array_equal(first, second)


def test_rejects_non_2d_input() -> None:
    with pytest.raises(ValueError):
        extract_dense_sift(np.zeros((16, 16, 3)))
    with pytest.raises(ValueError):
        image_gradients(np.zeros((16, 16, 3)))


def test_near_zero_descriptors_are_zeroed_not_amplified() -> None:
    """A raw descriptor of pure rounding noise must not become a unit vector."""
    from recognition.dense_sift import SIFT_MIN_NORM

    noise = np.full((1, 128), 1e-15)
    assert np.all(normalize_sift_descriptors(noise) == 0.0)

    # Just above the threshold the usual normalisation still applies.
    real = np.full((1, 128), SIFT_MIN_NORM)
    normalized = normalize_sift_descriptors(real)
    assert np.linalg.norm(normalized[0]) == pytest.approx(1.0)
