"""Tests for OpponentSIFT and RGB-SIFT.

Source-derived facts under test (van de Sande, Gevers & Snoek, TPAMI 2010):

* eq. (11): ``O1 = (R-G)/sqrt(2)``, ``O2 = (R+G-2B)/sqrt(6)``,
  ``O3 = (R+G+B)/sqrt(3)``
* "OpponentSIFT describes all the channels in the opponent color space
  (eq. (11)) using SIFT descriptors."
* "For the RGB-SIFT descriptor, SIFT descriptors are computed for every RGB
  channel independently."
* per-channel structure: "3x128 dimensions per descriptor, 128 per channel"
  (stated for the analogous HSV-SIFT), hence 384 here.
"""

from __future__ import annotations

import numpy as np
import pytest

from recognition.color_sift import (
    COLOR_SIFT_DIMENSION,
    DESCRIPTOR_TYPES,
    extract_descriptors,
    extract_opponent_sift,
    extract_proposal_descriptors,
    extract_rgb_sift,
    to_absolute_positions,
    to_intensity,
    to_opponent,
)
from recognition.dense_sift import extract_dense_sift
from selective_search.region import BBox

# black, white, pure red, pure green, pure blue
SWATCH = np.array(
    [[[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8
)


def _random_image(size: int = 40, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(size, size, 3)).astype(np.uint8)


# ----------------------------------------------------------------------
# Opponent colour transform, TPAMI 2010 eq. (11)
# ----------------------------------------------------------------------


def test_opponent_transform_reference_colours() -> None:
    opponent = to_opponent(SWATCH)[0]

    assert np.allclose(opponent[0], [0.0, 0.0, 0.0])  # black
    assert np.allclose(opponent[1], [0.0, 0.0, 765.0 / np.sqrt(3.0)], atol=1e-3)  # white
    assert np.allclose(
        opponent[2], [255 / np.sqrt(2.0), 255 / np.sqrt(6.0), 255 / np.sqrt(3.0)], atol=1e-3
    )  # red
    assert np.allclose(
        opponent[3], [-255 / np.sqrt(2.0), 255 / np.sqrt(6.0), 255 / np.sqrt(3.0)], atol=1e-3
    )  # green
    assert np.allclose(
        opponent[4], [0.0, -510 / np.sqrt(6.0), 255 / np.sqrt(3.0)], atol=1e-3
    )  # blue


def test_opponent_channels_are_signed_and_grey_is_colourless() -> None:
    greys = np.array([[[10, 10, 10], [200, 200, 200]]], dtype=np.uint8)
    opponent = to_opponent(greys)[0]
    # O1 and O2 vanish on the grey axis; only O3 carries intensity.
    assert np.allclose(opponent[:, 0], 0.0, atol=1e-4)
    assert np.allclose(opponent[:, 1], 0.0, atol=1e-4)
    assert opponent[1, 2] > opponent[0, 2]
    # O1 is negative for green-dominant pixels: the space is signed on purpose.
    assert to_opponent(np.array([[[0, 255, 0]]], dtype=np.uint8))[0, 0, 0] < 0


def test_opponent_offsets_cancel_for_a_white_light_source() -> None:
    """eq. (11) prose: "the offsets will cancel out if they are equal for all channels"."""
    image = np.array([[[30, 90, 150]]], dtype=np.float64)
    shifted = image + 40.0
    assert np.allclose(to_opponent(image)[0, 0, :2], to_opponent(shifted)[0, 0, :2], atol=1e-4)


def test_opponent_transform_shape_and_dtype() -> None:
    opponent = to_opponent(_random_image(8))
    assert opponent.shape == (8, 8, 3)
    assert opponent.dtype == np.float32
    with pytest.raises(ValueError):
        to_opponent(np.zeros((8, 8), dtype=np.uint8))


def test_intensity_conversion() -> None:
    intensity = to_intensity(SWATCH)[0]
    assert intensity.shape == (5,)
    assert intensity[0] == pytest.approx(0.0)
    assert intensity[1] == pytest.approx(255.0, abs=1e-3)
    assert intensity[2] == pytest.approx(0.299 * 255, abs=1e-3)
    # A 2-D array passes through unchanged.
    grey = np.arange(9, dtype=np.float32).reshape(3, 3)
    assert np.array_equal(to_intensity(grey), grey)


# ----------------------------------------------------------------------
# Dimensions
# ----------------------------------------------------------------------


def test_colour_descriptor_dimension_is_three_times_128() -> None:
    assert COLOR_SIFT_DIMENSION == 3 * 128 == 384
    image = _random_image(40)
    assert extract_opponent_sift(image, step=8).dimension == 384
    assert extract_rgb_sift(image, step=8).dimension == 384
    assert extract_descriptors(image, "sift", step=8).dimension == 128


def test_descriptor_types() -> None:
    assert DESCRIPTOR_TYPES == ("sift", "opponentsift", "rgbsift")
    with pytest.raises(ValueError):
        extract_descriptors(_random_image(20), "hsvsift")


# ----------------------------------------------------------------------
# Channel alignment and block structure
# ----------------------------------------------------------------------


def test_all_descriptor_types_share_one_sampling_grid() -> None:
    image = _random_image(40, seed=1)
    sift = extract_descriptors(image, "sift", step=6)
    opponent = extract_descriptors(image, "opponentsift", step=6)
    rgb = extract_descriptors(image, "rgbsift", step=6)

    assert sift.num_descriptors == opponent.num_descriptors == rgb.num_descriptors
    assert np.array_equal(sift.positions, opponent.positions)
    assert np.array_equal(sift.positions, rgb.positions)


def test_rgb_sift_blocks_are_the_per_channel_descriptors() -> None:
    """Block c must equal dense SIFT run on channel c alone."""
    image = _random_image(40, seed=2)
    combined = extract_rgb_sift(image, step=8).descriptors

    for channel_index in range(3):
        expected = extract_dense_sift(
            image[:, :, channel_index].astype(np.float64), step=8
        ).descriptors
        block = combined[:, channel_index * 128 : (channel_index + 1) * 128]
        assert np.allclose(block, expected, atol=1e-6)


def test_opponent_sift_blocks_are_the_per_opponent_channel_descriptors() -> None:
    image = _random_image(40, seed=3)
    opponent_image = to_opponent(image)
    combined = extract_opponent_sift(image, step=8).descriptors

    for channel_index in range(3):
        expected = extract_dense_sift(
            opponent_image[:, :, channel_index].astype(np.float64), step=8
        ).descriptors
        block = combined[:, channel_index * 128 : (channel_index + 1) * 128]
        assert np.allclose(block, expected, atol=1e-6)


def test_each_block_is_normalised_independently() -> None:
    """Per-channel L2 normalisation: every 128-block has unit norm, so the
    384-vector has norm sqrt(3) rather than 1."""
    image = _random_image(40, seed=4)
    descriptors = extract_opponent_sift(image, step=8).descriptors

    for channel_index in range(3):
        block = descriptors[:, channel_index * 128 : (channel_index + 1) * 128]
        assert np.allclose(np.linalg.norm(block, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(descriptors, axis=1), np.sqrt(3.0), atol=1e-5)


def test_opponent_o3_block_is_almost_the_intensity_descriptor() -> None:
    """TPAMI 2010: "The information in the O3 channel is equal to the intensity".

    O3 weights R, G and B equally while plain SIFT here uses BT.601 luma, so the
    two descriptors are close but not identical -- which is exactly why the
    intensity choice is documented as an implementation decision.
    """
    image = _random_image(40, seed=5)
    o3_block = extract_opponent_sift(image, step=8).descriptors[:, 256:384]
    intensity_descriptors = extract_descriptors(image, "sift", step=8).descriptors
    similarity = np.sum(o3_block * intensity_descriptors, axis=1)  # cosine, both unit norm
    assert np.mean(similarity) > 0.9


def test_a_grey_image_has_empty_colour_blocks() -> None:
    """On the grey axis O1 and O2 are identically zero, so their SIFT blocks vanish."""
    grey = np.repeat(
        np.random.default_rng(6).integers(0, 256, size=(32, 32, 1)).astype(np.uint8), 3, axis=2
    )
    descriptors = extract_opponent_sift(grey, step=8).descriptors
    assert np.allclose(descriptors[:, 0:128], 0.0)
    assert np.allclose(descriptors[:, 128:256], 0.0)
    assert np.all(np.linalg.norm(descriptors[:, 256:384], axis=1) > 0.9)


def test_rgb_sift_of_a_grey_image_repeats_the_same_block() -> None:
    grey = np.repeat(
        np.random.default_rng(7).integers(0, 256, size=(32, 32, 1)).astype(np.uint8), 3, axis=2
    )
    descriptors = extract_rgb_sift(grey, step=8).descriptors
    assert np.allclose(descriptors[:, 0:128], descriptors[:, 128:256])
    assert np.allclose(descriptors[:, 0:128], descriptors[:, 256:384])


# ----------------------------------------------------------------------
# Proposal crops
# ----------------------------------------------------------------------


def test_proposal_crop_matches_extracting_from_the_crop_directly() -> None:
    image = _random_image(60, seed=8)
    box = BBox(10, 5, 42, 45)
    from_proposal = extract_proposal_descriptors(image, box, "sift", step=8)
    from_crop = extract_descriptors(image[5:45, 10:42], "sift", step=8)

    assert np.array_equal(from_proposal.descriptors, from_crop.descriptors)
    assert np.array_equal(from_proposal.positions, from_crop.positions)


def test_proposal_positions_are_crop_relative() -> None:
    image = _random_image(60, seed=9)
    box = BBox(10, 5, 42, 45)
    result = extract_proposal_descriptors(image, box, "sift", step=8)

    # First window centre is (7.5, 7.5) inside the crop, not inside the image.
    assert result.positions[0].tolist() == [7.5, 7.5]
    absolute = to_absolute_positions(result.positions, box)
    assert absolute[0].tolist() == [17.5, 12.5]
    assert np.all(absolute[:, 0] >= box.x1) and np.all(absolute[:, 1] >= box.y1)


def test_proposal_accepts_arrays_and_tuples() -> None:
    image = _random_image(40, seed=10)
    reference = extract_proposal_descriptors(image, BBox(0, 0, 32, 32), "sift", step=8)
    from_tuple = extract_proposal_descriptors(image, (0, 0, 32, 32), "sift", step=8)
    from_array = extract_proposal_descriptors(
        image, np.array([0, 0, 32, 32], dtype=np.int32), "sift", step=8
    )
    assert np.array_equal(reference.descriptors, from_tuple.descriptors)
    assert np.array_equal(reference.descriptors, from_array.descriptors)


def test_small_proposal_yields_an_empty_descriptor_set() -> None:
    """A crop narrower than the 16-pixel support cannot hold one window."""
    image = _random_image(40, seed=11)
    result = extract_proposal_descriptors(image, BBox(0, 0, 10, 30), "opponentsift", step=1)

    assert result.num_descriptors == 0
    assert result.descriptors.shape == (0, 384)
    assert result.positions.shape == (0, 2)


def test_proposal_exactly_the_support_size_gives_one_descriptor() -> None:
    image = _random_image(40, seed=12)
    result = extract_proposal_descriptors(image, BBox(3, 4, 19, 20), "rgbsift", step=1)
    assert result.num_descriptors == 1
    assert result.descriptors.shape == (1, 384)


def test_invalid_boxes_are_rejected() -> None:
    image = _random_image(40, seed=13)
    with pytest.raises(ValueError):
        extract_proposal_descriptors(image, (10, 10, 10, 20))
    with pytest.raises(ValueError):
        # Wrong number of coordinates (passed as an array so the check is a
        # runtime one, which is what a caller reading a file would hit).
        extract_proposal_descriptors(image, np.array([0, 0, 5], dtype=np.int32))


def test_absolute_position_conversion_validates_shape() -> None:
    with pytest.raises(ValueError):
        to_absolute_positions(np.zeros((3, 3), dtype=np.float32), (0, 0, 10, 10))


def test_end_to_end_from_a_selective_search_proposal() -> None:
    """Phase 6 proposal -> Phase 7 descriptors, with no coordinate conversion."""
    from segmentation.felzenszwalb import segment_image
    from selective_search.adjacency import build_adjacency
    from selective_search.color_hist import attach_color_histograms
    from selective_search.color_space import convert_color_space
    from selective_search.hierarchical_grouping import group_regions
    from selective_search.proposals import generate_proposals
    from selective_search.region import build_regions
    from selective_search.similarity import IJCV2013_ALL
    from selective_search.texture_hist import attach_texture_histograms

    rng = np.random.default_rng(14)
    image = rng.integers(0, 256, size=(48, 64, 3)).astype(np.uint8)
    label_map = segment_image(image, k=100.0, min_size=20).label_map
    color_image = convert_color_space(image, "hsv")
    regions = build_regions(label_map)
    attach_color_histograms(regions, color_image, label_map)
    attach_texture_histograms(regions, color_image, label_map)
    hierarchy = group_regions(
        regions, build_adjacency(label_map), int(label_map.size), IJCV2013_ALL
    )
    proposals = generate_proposals({"hsv_k100": hierarchy}, seed=0, min_box_size=20)

    assert len(proposals) > 0
    for proposal in proposals.top_k(3):
        result = extract_proposal_descriptors(image, proposal.bbox, "opponentsift", step=4)
        assert result.dimension == 384
        assert result.descriptors.shape[0] == result.positions.shape[0]
        # Positions stay inside the crop.
        crop_height = proposal.bbox.height
        crop_width = proposal.bbox.width
        if result.num_descriptors:
            assert np.all(result.positions[:, 0] < crop_width)
            assert np.all(result.positions[:, 1] < crop_height)


def test_explicit_formulas_agree_with_the_documented_matrix() -> None:
    """to_opponent uses the three expressions of eq. (11); OPPONENT_MATRIX is the
    same transform written as a matrix, kept as the documented definition."""
    from recognition.color_sift import OPPONENT_MATRIX

    image = _random_image(12, seed=15).astype(np.float64)
    via_matrix = image @ OPPONENT_MATRIX.T
    assert np.allclose(to_opponent(image), via_matrix, atol=1e-4)


def test_grey_axis_colour_channels_are_exactly_zero() -> None:
    """Exactness matters: a residue of 1e-14 would be normalised up to unit norm."""
    grey = np.repeat(
        np.random.default_rng(16).integers(0, 256, size=(16, 16, 1)).astype(np.uint8), 3, axis=2
    )
    opponent = to_opponent(grey)
    assert np.all(opponent[:, :, 0] == 0.0)
    assert np.all(opponent[:, :, 1] == 0.0)
