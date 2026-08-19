"""Tests for the bag-of-visual-words histogram.

Source-derived fact under test (van de Sande, Gevers & Snoek, TPAMI 2010, §IV --
the software ICCV 2011 §4 says it used):

    "To be independent of the total number of descriptors in an image, the
     feature vector is normalized to sum to 1."

i.e. L1 normalisation of the word counts.
"""

from __future__ import annotations

import numpy as np
import pytest

from recognition.bow import BOW_NORMALIZATIONS, bow_histogram, encode_bow
from recognition.vocabulary import VisualVocabulary


def _vocabulary(centers: np.ndarray, descriptor_type: str = "sift") -> VisualVocabulary:
    return VisualVocabulary(centers=centers, descriptor_type=descriptor_type)


# ----------------------------------------------------------------------
# Histogram, hand-calculated
# ----------------------------------------------------------------------


def test_histogram_hand_calculated() -> None:
    """word_ids = [0,1,1,3], V = 4 -> counts [1,2,0,1] -> L1 [0.25,0.5,0,0.25]."""
    word_ids = np.array([0, 1, 1, 3], dtype=np.int32)

    raw = bow_histogram(word_ids, 4, normalize="none")
    assert raw.tolist() == [1.0, 2.0, 0.0, 1.0]

    normalized = bow_histogram(word_ids, 4)
    assert normalized.tolist() == [0.25, 0.5, 0.0, 0.25]
    assert normalized.sum() == pytest.approx(1.0)
    assert normalized.dtype == np.float32


def test_default_normalisation_is_l1() -> None:
    assert BOW_NORMALIZATIONS == ("l1", "none")
    word_ids = np.array([2, 2, 2], dtype=np.int32)
    assert bow_histogram(word_ids, 4).tolist() == [0.0, 0.0, 1.0, 0.0]


def test_histogram_is_independent_of_the_number_of_descriptors() -> None:
    """The paper's stated reason for normalising: a bigger crop must not dominate."""
    small = np.array([0, 1], dtype=np.int32)
    large = np.array([0] * 100 + [1] * 100, dtype=np.int32)
    assert np.allclose(bow_histogram(small, 3), bow_histogram(large, 3))
    assert not np.allclose(
        bow_histogram(small, 3, normalize="none"), bow_histogram(large, 3, normalize="none")
    )


def test_single_word_and_all_same_word() -> None:
    assert bow_histogram(np.array([1], dtype=np.int32), 3).tolist() == [0.0, 1.0, 0.0]
    assert bow_histogram(np.array([1, 1, 1, 1], dtype=np.int32), 3).tolist() == [0.0, 1.0, 0.0]


def test_empty_input_gives_an_all_zero_histogram() -> None:
    """Matching the reference's NormalizeRows.m: rows that start at zero stay zero."""
    histogram = bow_histogram(np.zeros((0,), dtype=np.int32), 5)
    assert histogram.shape == (5,)
    assert np.all(histogram == 0.0)
    assert not np.any(np.isnan(histogram))


def test_histogram_length_is_fixed_by_the_vocabulary_not_the_data() -> None:
    """Words that never occur still get their (zero) bin."""
    histogram = bow_histogram(np.array([0, 0], dtype=np.int32), 1000)
    assert histogram.shape == (1000,)
    assert histogram[0] == pytest.approx(1.0)
    assert np.count_nonzero(histogram) == 1


def test_histogram_rejects_invalid_ids() -> None:
    with pytest.raises(ValueError, match="word ids must lie"):
        bow_histogram(np.array([0, 4], dtype=np.int32), 4)
    with pytest.raises(ValueError, match="word ids must lie"):
        bow_histogram(np.array([-1], dtype=np.int32), 4)
    with pytest.raises(TypeError):
        bow_histogram(np.array([0.5, 1.5]), 4)
    with pytest.raises(ValueError, match="1-D"):
        bow_histogram(np.zeros((2, 2), dtype=np.int32), 4)
    with pytest.raises(ValueError, match="vocabulary_size"):
        bow_histogram(np.array([0], dtype=np.int32), 0)
    with pytest.raises(ValueError, match="normalize"):
        bow_histogram(np.array([0], dtype=np.int32), 4, normalize="l2")


# ----------------------------------------------------------------------
# encode_bow: the (K, D) -> (V,) transition
# ----------------------------------------------------------------------


def test_encode_bow_end_to_end_hand_calculated() -> None:
    """Three descriptors near centre 0 and one near centre 1 -> [0.75, 0.25]."""
    vocabulary = _vocabulary(np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32))
    descriptors = np.array(
        [[0.0, 0.0], [1.0, 1.0], [0.5, 0.2], [9.0, 9.5]], dtype=np.float32
    )

    histogram = encode_bow(descriptors, vocabulary)
    assert histogram.shape == (2,)
    assert histogram.tolist() == [0.75, 0.25]


def test_encode_bow_fixes_the_length_regardless_of_k() -> None:
    """The educational point: (K, D) -> (V,) with V independent of K."""
    rng = np.random.default_rng(0)
    vocabulary = _vocabulary(rng.random((32, 128)).astype(np.float32))

    for num_descriptors in (1, 17, 250):
        descriptors = rng.random((num_descriptors, 128)).astype(np.float32)
        histogram = encode_bow(descriptors, vocabulary)
        assert histogram.shape == (32,)
        assert histogram.sum() == pytest.approx(1.0, abs=1e-6)


def test_encode_bow_of_an_empty_descriptor_set() -> None:
    """A proposal too small for one SIFT window still yields a valid (V,) vector."""
    vocabulary = _vocabulary(np.zeros((16, 384), dtype=np.float32) + np.arange(16)[:, None])
    histogram = encode_bow(np.zeros((0, 384), dtype=np.float32), vocabulary)
    assert histogram.shape == (16,)
    assert np.all(histogram == 0.0)


def test_encode_bow_rejects_the_wrong_descriptor_width() -> None:
    sift_vocabulary = _vocabulary(np.zeros((8, 128), dtype=np.float32) + np.arange(8)[:, None])
    with pytest.raises(ValueError, match="does not match"):
        encode_bow(np.zeros((4, 384), dtype=np.float32), sift_vocabulary)


@pytest.mark.parametrize("chunk_size", [1, 3, 1000])
def test_encode_bow_is_chunk_independent(chunk_size: int) -> None:
    rng = np.random.default_rng(1)
    vocabulary = _vocabulary(rng.random((12, 6)).astype(np.float32))
    descriptors = rng.random((29, 6)).astype(np.float32)

    reference = encode_bow(descriptors, vocabulary, chunk_size=500)
    assert np.array_equal(encode_bow(descriptors, vocabulary, chunk_size=chunk_size), reference)


def test_encode_bow_raw_counts_sum_to_k() -> None:
    rng = np.random.default_rng(2)
    vocabulary = _vocabulary(rng.random((10, 4)).astype(np.float32))
    descriptors = rng.random((37, 4)).astype(np.float32)
    counts = encode_bow(descriptors, vocabulary, normalize="none")
    assert counts.sum() == pytest.approx(37.0)


# ----------------------------------------------------------------------
# End to end from real descriptors
# ----------------------------------------------------------------------


def test_phase_7_descriptors_encode_to_a_fixed_length_vector() -> None:
    """Phase 7 -> Phase 8 on a real crop, for each descriptor type."""
    from recognition.color_sift import extract_descriptors
    from recognition.vocabulary import build_vocabulary, sample_descriptors

    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, size=(48, 48, 3)).astype(np.uint8)

    for descriptor_type, dimension in (
        ("sift", 128),
        ("opponentsift", 384),
        ("rgbsift", 384),
    ):
        descriptors = extract_descriptors(image, descriptor_type, step=8).descriptors
        assert descriptors.shape[1] == dimension

        training = sample_descriptors([descriptors], max_descriptors=200, seed=0)
        vocabulary = build_vocabulary(
            training, size=8, descriptor_type=descriptor_type, seed=0
        )
        histogram = encode_bow(descriptors, vocabulary)

        assert vocabulary.descriptor_dim == dimension
        assert histogram.shape == (8,)
        assert histogram.sum() == pytest.approx(1.0, abs=1e-6)


def test_a_vocabulary_trained_on_one_type_rejects_another() -> None:
    from recognition.color_sift import extract_descriptors
    from recognition.vocabulary import build_vocabulary, sample_descriptors

    rng = np.random.default_rng(4)
    image = rng.integers(0, 256, size=(48, 48, 3)).astype(np.uint8)
    sift = extract_descriptors(image, "sift", step=8).descriptors
    opponent = extract_descriptors(image, "opponentsift", step=8).descriptors

    vocabulary = build_vocabulary(
        sample_descriptors([sift], max_descriptors=100, seed=0),
        size=4,
        descriptor_type="sift",
        seed=0,
    )
    with pytest.raises(ValueError, match="needs its own codebook"):
        encode_bow(opponent, vocabulary)
