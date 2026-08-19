"""Tests for the spatial pyramid representation.

Source-derived facts under test:

* IJCV 2013 §4: "a spatial pyramid with 4 levels using a 1x1, 2x2, 3x3. and 4x4
  division.  This gives a total feature vector length of 360,000."
* ICCV 2011 §4: "a visual codebook of size 4,096 and a spatial pyramid with 4
  levels" (divisions not listed).
* TPAMI 2010 §IV: each feature vector "is normalized to sum to 1"; eq. (20) and
  the following paragraph put the pyramid weights (1/4 per quarter, 1 for the
  whole image) inside the *kernel*, not in the feature vector.
"""

from __future__ import annotations

import numpy as np
import pytest

from recognition.spatial_pyramid import (
    DESCRIPTOR_FAMILY_ORDER,
    GLOBAL_LAYOUT,
    ICCV2011_PYRAMID,
    IJCV2013_PYRAMID,
    LAZEBNIK_PYRAMID,
    SpatialLevel,
    SpatialPyramid,
    assign_cells,
    concatenate_families,
    encode_spatial_bow,
    total_feature_dimension,
)

# 1x1 + 2x2 = 5 cells: small enough to write every expected histogram out.
TINY_PYRAMID = SpatialPyramid((SpatialLevel(1, 1), SpatialLevel(2, 2)))


# ----------------------------------------------------------------------
# Layout and dimensions
# ----------------------------------------------------------------------


def test_ijcv_layout_is_the_papers_four_levels() -> None:
    """1x1, 2x2, 3x3, 4x4 -> 1 + 4 + 9 + 16 = 30 cells."""
    assert [str(level) for level in IJCV2013_PYRAMID.levels] == ["1x1", "2x2", "3x3", "4x4"]
    assert IJCV2013_PYRAMID.num_levels == 4
    assert IJCV2013_PYRAMID.num_cells == 1 + 4 + 9 + 16 == 30
    assert IJCV2013_PYRAMID.describe() == "1x1 + 2x2 + 3x3 + 4x4 = 30 cells"


def test_this_is_not_the_lazebnik_pyramid() -> None:
    """Lazebnik's standard scheme is 1x1 + 2x2 + 4x4 = 21 cells over 3 levels."""
    assert LAZEBNIK_PYRAMID.num_cells == 1 + 4 + 16 == 21
    assert LAZEBNIK_PYRAMID.num_levels == 3
    assert IJCV2013_PYRAMID.num_cells != LAZEBNIK_PYRAMID.num_cells


def test_ijcv_total_feature_length_is_360000() -> None:
    """3 descriptor types x 4,000 words x 30 cells = 360,000, the paper's number."""
    families, vocabulary, cells = 3, 4000, IJCV2013_PYRAMID.num_cells
    assert cells == 30
    assert families * vocabulary * cells == 360_000
    assert total_feature_dimension(IJCV2013_PYRAMID, vocabulary, families) == 360_000
    # One family alone is a thirtieth of that per word: 30 * 4000 = 120,000.
    assert IJCV2013_PYRAMID.feature_dimension(vocabulary) == 120_000


def test_iccv_dimension_follows_from_the_assumed_layout() -> None:
    """ICCV states 4,096 words and "4 levels" but not the divisions.

    With the IJCV divisions (the documented assumption) the total is
    3 x 4,096 x 30 = 368,640.  The 4,096 is from the paper; the 30 is inferred.
    """
    assert ICCV2011_PYRAMID.num_cells == 30
    assert total_feature_dimension(ICCV2011_PYRAMID, 4096, 3) == 368_640


def test_level_offsets_and_weights() -> None:
    assert IJCV2013_PYRAMID.level_offsets == (0, 1, 5, 14)
    weights = IJCV2013_PYRAMID.cell_weights
    assert weights.shape == (30,)
    # TPAMI 2010: whole image weight 1, each quarter 1/4, and by the same rule
    # 1/9 and 1/16 for the finer levels.
    assert weights[0] == pytest.approx(1.0)
    assert np.allclose(weights[1:5], 0.25)
    assert np.allclose(weights[5:14], 1 / 9)
    assert np.allclose(weights[14:30], 1 / 16)


def test_level_and_pyramid_validation() -> None:
    with pytest.raises(ValueError):
        SpatialLevel(0, 3)
    with pytest.raises(ValueError):
        SpatialPyramid(())
    with pytest.raises(ValueError):
        IJCV2013_PYRAMID.feature_dimension(0)
    with pytest.raises(ValueError):
        total_feature_dimension(IJCV2013_PYRAMID, 4000, 0)


# ----------------------------------------------------------------------
# Cell assignment and boundaries
# ----------------------------------------------------------------------


def test_cell_assignment_quadrants() -> None:
    """8x8 crop, 2x2 level: quadrant membership is hand-checkable."""
    positions = np.array([[1, 1], [7, 1], [1, 7], [7, 7]], dtype=np.float32)
    cells = assign_cells(positions, 8, 8, TINY_PYRAMID)

    assert cells.shape == (4, 2)
    assert cells[:, 0].tolist() == [0, 0, 0, 0]  # everything is in the 1x1 cell
    # Row-major within the level, offset by 1 for the preceding 1x1 level.
    assert cells[:, 1].tolist() == [1, 2, 3, 4]


def test_boundary_points_go_to_the_right_and_lower_cell() -> None:
    """Half-open cells: x on a vertical split belongs to the cell on its right."""
    positions = np.array(
        [
            [4.0, 1.0],  # exactly on the vertical split of an 8-wide crop
            [3.999, 1.0],  # just left of it
            [1.0, 4.0],  # exactly on the horizontal split
            [1.0, 3.999],  # just above it
            [4.0, 4.0],  # exactly at the centre
        ],
        dtype=np.float32,
    )
    cells = assign_cells(positions, 8, 8, TINY_PYRAMID)[:, 1]
    assert cells.tolist() == [2, 1, 3, 1, 4]


def test_corner_points_are_kept_not_dropped() -> None:
    positions = np.array([[0.0, 0.0], [7.999, 7.999], [8.0, 8.0]], dtype=np.float32)
    cells = assign_cells(positions, 8, 8, TINY_PYRAMID)[:, 1]
    # The out-of-range (8, 8) is clamped into the last cell rather than lost.
    assert cells.tolist() == [1, 4, 4]


def test_every_descriptor_lands_in_exactly_one_cell_per_level() -> None:
    rng = np.random.default_rng(0)
    positions = rng.uniform(0, 40, size=(200, 2)).astype(np.float32)
    cells = assign_cells(positions, 40, 40, IJCV2013_PYRAMID)

    assert cells.shape == (200, 4)
    for level_index, (level, offset) in enumerate(
        zip(IJCV2013_PYRAMID.levels, IJCV2013_PYRAMID.level_offsets)
    ):
        column = cells[:, level_index]
        assert np.all(column >= offset)
        assert np.all(column < offset + level.num_cells)


def test_non_square_crops_use_independent_axes() -> None:
    """A 3x3 level over a 30x9 crop splits x at 10, 20 and y at 3, 6."""
    level_pyramid = SpatialPyramid((SpatialLevel(3, 3),))
    positions = np.array([[0, 0], [10, 3], [29, 8], [9.9, 2.9]], dtype=np.float32)
    cells = assign_cells(positions, 30, 9, level_pyramid)[:, 0]
    assert cells.tolist() == [0, 4, 8, 0]


def test_assign_cells_validation() -> None:
    with pytest.raises(ValueError):
        assign_cells(np.zeros((2, 2)), 0, 8)
    with pytest.raises(ValueError):
        assign_cells(np.zeros((2, 3)), 8, 8)
    assert assign_cells(np.zeros((0, 2)), 8, 8, TINY_PYRAMID).shape == (0, 2)


# ----------------------------------------------------------------------
# The complete feature, hand-calculated
# ----------------------------------------------------------------------


def test_hand_calculated_feature() -> None:
    """8x8 crop, V=4, one descriptor per quadrant with a distinct word.

    Expected, cell by cell (each L1-normalised on its own):

        cell 0 (1x1, all four words)   -> [0.25, 0.25, 0.25, 0.25]
        cell 1 (top-left,     word 0)  -> [1, 0, 0, 0]
        cell 2 (top-right,    word 1)  -> [0, 1, 0, 0]
        cell 3 (bottom-left,  word 2)  -> [0, 0, 1, 0]
        cell 4 (bottom-right, word 3)  -> [0, 0, 0, 1]
    """
    positions = np.array([[1, 1], [7, 1], [1, 7], [7, 7]], dtype=np.float32)
    word_ids = np.array([0, 1, 2, 3], dtype=np.int32)

    feature = encode_spatial_bow(word_ids, positions, 8, 8, 4, TINY_PYRAMID)

    assert feature.shape == (5 * 4,)
    assert feature.tolist() == [
        0.25, 0.25, 0.25, 0.25,
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    ]


def test_hand_calculated_feature_with_repeated_words() -> None:
    """Two descriptors of word 1 and one of word 0, all in the top-left quadrant."""
    positions = np.array([[1, 1], [2, 2], [3, 1]], dtype=np.float32)
    word_ids = np.array([0, 1, 1], dtype=np.int32)

    feature = encode_spatial_bow(word_ids, positions, 8, 8, 2, TINY_PYRAMID).reshape(5, 2)

    # 1/3 is not exactly representable in float32, hence approx.
    assert feature[0].tolist() == pytest.approx([1 / 3, 2 / 3])  # whole region
    assert feature[1].tolist() == pytest.approx([1 / 3, 2 / 3])  # top-left holds all three
    assert np.all(feature[2:] == 0.0)  # the other quadrants are empty


def test_raw_counts_without_normalisation() -> None:
    positions = np.array([[1, 1], [2, 2], [3, 1]], dtype=np.float32)
    word_ids = np.array([0, 1, 1], dtype=np.int32)

    counts = encode_spatial_bow(
        word_ids, positions, 8, 8, 2, TINY_PYRAMID, normalize="none"
    ).reshape(5, 2)
    assert counts[0].tolist() == [1.0, 2.0]
    assert counts[1].tolist() == [1.0, 2.0]
    assert counts.sum() == 6.0  # each descriptor counted once per level


# ----------------------------------------------------------------------
# Normalisation
# ----------------------------------------------------------------------


def test_each_cell_is_normalised_independently() -> None:
    """Non-empty cells sum to 1 individually, so the whole vector sums to the
    number of non-empty cells -- not to 1."""
    rng = np.random.default_rng(1)
    positions = rng.uniform(0, 32, size=(300, 2)).astype(np.float32)
    word_ids = rng.integers(0, 10, size=300).astype(np.int32)

    feature = encode_spatial_bow(word_ids, positions, 32, 32, 10, IJCV2013_PYRAMID)
    per_cell = feature.reshape(30, 10)
    sums = per_cell.sum(axis=1)

    assert np.allclose(sums, 1.0, atol=1e-6)
    assert feature.sum() == pytest.approx(30.0, abs=1e-4)


def test_level_weights_are_not_baked_into_the_feature() -> None:
    """TPAMI eq. (20) applies the weights in the kernel; the vector stays unweighted."""
    positions = np.array([[1, 1], [7, 7]], dtype=np.float32)
    word_ids = np.array([0, 1], dtype=np.int32)
    feature = encode_spatial_bow(word_ids, positions, 8, 8, 2, TINY_PYRAMID).reshape(5, 2)

    # If the 1/4 quarter weight had been applied, these would be 0.25.
    assert feature[1].tolist() == [1.0, 0.0]
    assert feature[4].tolist() == [0.0, 1.0]
    assert TINY_PYRAMID.cell_weights[1] == pytest.approx(0.25)  # available separately


def test_global_layout_reproduces_the_phase_8_histogram() -> None:
    from recognition.bow import bow_histogram

    rng = np.random.default_rng(2)
    word_ids = rng.integers(0, 6, size=50).astype(np.int32)
    positions = rng.uniform(0, 20, size=(50, 2)).astype(np.float32)

    spatial = encode_spatial_bow(word_ids, positions, 20, 20, 6, GLOBAL_LAYOUT)
    global_histogram = bow_histogram(word_ids, 6)
    assert np.allclose(spatial, global_histogram)


def test_spatial_feature_distinguishes_arrangements_that_bow_cannot() -> None:
    """The educational point: same words, different places, different feature."""
    from recognition.bow import bow_histogram

    word_ids = np.array([0, 1], dtype=np.int32)
    left_then_right = np.array([[1, 1], [7, 1]], dtype=np.float32)
    right_then_left = np.array([[7, 1], [1, 1]], dtype=np.float32)

    assert np.array_equal(bow_histogram(word_ids, 2), bow_histogram(word_ids, 2))
    first = encode_spatial_bow(word_ids, left_then_right, 8, 8, 2, TINY_PYRAMID)
    second = encode_spatial_bow(word_ids, right_then_left, 8, 8, 2, TINY_PYRAMID)
    assert not np.array_equal(first, second)
    # ... while their global histograms are identical.
    assert np.array_equal(first[:2], second[:2])


# ----------------------------------------------------------------------
# Empty cells and empty input
# ----------------------------------------------------------------------


def test_empty_cells_are_exact_zero_blocks() -> None:
    """One descriptor in the top-left: 29 of the 30 cells stay all-zero."""
    positions = np.array([[1.0, 1.0]], dtype=np.float32)
    word_ids = np.array([3], dtype=np.int32)

    feature = encode_spatial_bow(word_ids, positions, 40, 40, 5, IJCV2013_PYRAMID).reshape(30, 5)
    occupied = np.flatnonzero(feature.sum(axis=1) > 0)

    # One cell per level contains the descriptor: 4 occupied, 26 empty.
    assert occupied.size == 4
    assert np.all(feature[occupied] == np.array([0, 0, 0, 1, 0], dtype=np.float32))
    empty = np.setdiff1d(np.arange(30), occupied)
    assert np.all(feature[empty] == 0.0)
    assert not np.any(np.isnan(feature))


def test_no_descriptors_gives_an_all_zero_feature() -> None:
    feature = encode_spatial_bow(
        np.zeros((0,), dtype=np.int32), np.zeros((0, 2), dtype=np.float32), 16, 16, 7
    )
    assert feature.shape == (30 * 7,)
    assert np.all(feature == 0.0)
    assert not np.any(np.isnan(feature))


def test_encode_validation() -> None:
    positions = np.array([[1.0, 1.0]], dtype=np.float32)
    with pytest.raises(ValueError, match="normalize"):
        encode_spatial_bow(np.array([0]), positions, 8, 8, 2, TINY_PYRAMID, normalize="l2")
    with pytest.raises(ValueError, match="vocabulary_size"):
        encode_spatial_bow(np.array([0]), positions, 8, 8, 0, TINY_PYRAMID)
    with pytest.raises(ValueError, match="word ids must lie"):
        encode_spatial_bow(np.array([5]), positions, 8, 8, 2, TINY_PYRAMID)
    with pytest.raises(ValueError, match="same descriptors"):
        encode_spatial_bow(np.array([0, 1]), positions, 8, 8, 2, TINY_PYRAMID)
    with pytest.raises(TypeError):
        encode_spatial_bow(np.array([0.5]), positions, 8, 8, 2, TINY_PYRAMID)


# ----------------------------------------------------------------------
# Descriptor families
# ----------------------------------------------------------------------


def test_family_concatenation_order() -> None:
    features = {
        "rgbsift": np.array([3.0, 3.0], dtype=np.float32),
        "sift": np.array([1.0, 1.0], dtype=np.float32),
        "opponentsift": np.array([2.0, 2.0], dtype=np.float32),
    }
    combined = concatenate_families(features)

    assert DESCRIPTOR_FAMILY_ORDER == ("sift", "opponentsift", "rgbsift")
    assert combined.tolist() == [1.0, 1.0, 2.0, 2.0, 3.0, 3.0]
    assert combined.dtype == np.float32


def test_family_concatenation_accepts_a_subset_and_a_sequence() -> None:
    combined = concatenate_families(
        [("rgbsift", np.array([9.0])), ("sift", np.array([1.0]))]
    )
    assert combined.tolist() == [1.0, 9.0]


def test_family_concatenation_rejects_unknown_families() -> None:
    with pytest.raises(ValueError, match="no concatenation position"):
        concatenate_families({"hsvsift": np.array([1.0])})
    with pytest.raises(ValueError, match="no features"):
        concatenate_families({})
    with pytest.raises(ValueError, match="must be 1-D"):
        concatenate_families({"sift": np.zeros((2, 2))})


def test_three_families_reach_the_published_total() -> None:
    """Each family contributes C * V; three of them make the paper's 360,000."""
    per_family = IJCV2013_PYRAMID.feature_dimension(4000)
    combined = concatenate_families(
        {name: np.zeros(per_family, dtype=np.float32) for name in DESCRIPTOR_FAMILY_ORDER}
    )
    assert per_family == 120_000
    assert combined.shape == (360_000,)


def test_families_keep_their_own_vocabularies() -> None:
    """Different vocabulary sizes per family concatenate to the sum of C*V_f."""
    sift = np.zeros(TINY_PYRAMID.feature_dimension(4), dtype=np.float32)
    colour = np.zeros(TINY_PYRAMID.feature_dimension(6), dtype=np.float32)
    combined = concatenate_families({"sift": sift, "opponentsift": colour})
    assert combined.shape == (5 * 4 + 5 * 6,)


# ----------------------------------------------------------------------
# End to end
# ----------------------------------------------------------------------


def test_end_to_end_from_descriptors_of_one_proposal() -> None:
    """Phases 7-9 on one crop, for all three descriptor families."""
    from recognition.color_sift import extract_descriptors
    from recognition.vocabulary import assign_words, build_vocabulary, sample_descriptors

    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, size=(64, 48, 3)).astype(np.uint8)
    height, width = image.shape[:2]
    pyramid = IJCV2013_PYRAMID
    vocabulary_size = 12

    features: dict[str, np.ndarray] = {}
    for family in DESCRIPTOR_FAMILY_ORDER:
        local = extract_descriptors(image, family, step=6)
        vocabulary = build_vocabulary(
            sample_descriptors([local.descriptors], max_descriptors=500, seed=0),
            size=vocabulary_size,
            descriptor_type=family,
            seed=0,
        )
        word_ids = assign_words(local.descriptors, vocabulary)
        features[family] = encode_spatial_bow(
            word_ids, local.positions, width, height, vocabulary_size, pyramid
        )
        assert features[family].shape == (30 * vocabulary_size,)

    combined = concatenate_families(features)
    assert combined.shape == (3 * 30 * vocabulary_size,)
    assert np.all(np.isfinite(combined))
    # Every family's cells are individually normalised.
    for feature in features.values():
        sums = feature.reshape(30, vocabulary_size).sum(axis=1)
        assert np.all((np.isclose(sums, 1.0, atol=1e-6)) | (sums == 0.0))
