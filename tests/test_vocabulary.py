"""Tests for the visual vocabulary and hard visual-word assignment.

Source-derived facts under test (van de Sande, Gevers & Snoek, TPAMI 2010, §IV --
the software ICCV 2011 §4 says it used):

* "A descriptor is assigned to the codebook element which is closest in Euclidian
  space."
* "The visual codebook is constructed by applying k-means clustering to 200,000
  randomly sampled descriptors [...] visual codebooks with 4,000 elements."
* ICCV 2011 §4: "a visual codebook of size 4,096".
"""

from __future__ import annotations

import numpy as np
import pytest

from recognition.vocabulary import (
    CLUSTERING_METHODS,
    ICCV2011_VOCABULARY_SIZE,
    IJCV2013_VOCABULARY_SIZE,
    VOCABULARY_SAMPLE_SIZE,
    VisualVocabulary,
    assign_words,
    build_vocabulary,
    iter_descriptor_files,
    load_vocabulary,
    sample_descriptors,
    save_vocabulary,
)

TWO_CENTERS = np.array([[0.0, 0.0], [10.0, 10.0]], dtype=np.float32)


def _vocabulary(centers: np.ndarray = TWO_CENTERS, descriptor_type: str = "sift"):
    return VisualVocabulary(centers=centers, descriptor_type=descriptor_type)


# ----------------------------------------------------------------------
# Paper constants
# ----------------------------------------------------------------------


def test_paper_constants() -> None:
    assert ICCV2011_VOCABULARY_SIZE == 4096  # ICCV 2011 Sec. 4
    assert IJCV2013_VOCABULARY_SIZE == 4000  # IJCV 2013 Sec. 4 / TPAMI 2010
    assert VOCABULARY_SAMPLE_SIZE == 200_000  # TPAMI 2010 Sec. IV
    assert CLUSTERING_METHODS == ("kmeans", "minibatch_kmeans")


def test_ijcv_feature_length_arithmetic() -> None:
    """IJCV 2013: 3 descriptor types x 4,000 words x 30 cells = 360,000."""
    cells = 1 + 4 + 9 + 16
    assert 3 * IJCV2013_VOCABULARY_SIZE * cells == 360_000


# ----------------------------------------------------------------------
# VisualVocabulary object
# ----------------------------------------------------------------------


def test_valid_construction() -> None:
    vocabulary = _vocabulary()
    assert vocabulary.size == 2
    assert vocabulary.descriptor_dim == 2
    assert vocabulary.descriptor_type == "sift"
    assert vocabulary.metric == "euclidean"
    assert vocabulary.centers.dtype == np.float32
    assert "sift" in vocabulary.describe()


def test_rejects_bad_centers() -> None:
    with pytest.raises(ValueError, match="must be"):
        VisualVocabulary(centers=np.zeros(4), descriptor_type="sift")
    with pytest.raises(ValueError, match="non-empty"):
        VisualVocabulary(centers=np.zeros((0, 8)), descriptor_type="sift")
    with pytest.raises(ValueError, match="non-finite"):
        VisualVocabulary(centers=np.array([[0.0, np.nan]]), descriptor_type="sift")
    with pytest.raises(ValueError, match="non-finite"):
        VisualVocabulary(centers=np.array([[0.0, np.inf]]), descriptor_type="sift")
    with pytest.raises(ValueError, match="euclidean"):
        VisualVocabulary(centers=TWO_CENTERS, descriptor_type="sift", metric="cosine")


def test_descriptor_dimension_is_enforced() -> None:
    """A 128-d SIFT codebook must refuse 384-d colour descriptors, and vice versa."""
    sift_vocabulary = _vocabulary(np.zeros((5, 128), dtype=np.float32), "sift")
    color_vocabulary = _vocabulary(np.zeros((5, 384), dtype=np.float32), "opponentsift")

    with pytest.raises(ValueError, match="does not match"):
        sift_vocabulary.check_descriptors(np.zeros((3, 384), dtype=np.float32))
    with pytest.raises(ValueError, match="does not match"):
        color_vocabulary.check_descriptors(np.zeros((3, 128), dtype=np.float32))
    # The right width passes.
    assert sift_vocabulary.check_descriptors(np.zeros((3, 128))).shape == (3, 128)


def test_descriptor_type_is_preserved_and_independent_of_dimension() -> None:
    for descriptor_type, dimension in (("sift", 128), ("opponentsift", 384), ("rgbsift", 384)):
        vocabulary = _vocabulary(np.zeros((4, dimension), dtype=np.float32), descriptor_type)
        assert vocabulary.descriptor_type == descriptor_type
        assert vocabulary.descriptor_dim == dimension


# ----------------------------------------------------------------------
# k-means training
# ----------------------------------------------------------------------


def test_kmeans_recovers_two_separated_clusters() -> None:
    """Two tight blobs at [0,0] and [10,10]; V=2 must land one centre on each.

    Cluster labels can permute, so the test sorts the centres instead of
    assuming an order.
    """
    rng = np.random.default_rng(0)
    blob_a = rng.normal(0.0, 0.1, size=(50, 2))
    blob_b = rng.normal(10.0, 0.1, size=(50, 2))
    descriptors = np.vstack([blob_a, blob_b]).astype(np.float32)

    vocabulary = build_vocabulary(descriptors, size=2, descriptor_type="test", seed=0)
    centers = vocabulary.centers[np.argsort(vocabulary.centers[:, 0])]

    assert vocabulary.size == 2
    assert np.allclose(centers[0], [0.0, 0.0], atol=0.1)
    assert np.allclose(centers[1], [10.0, 10.0], atol=0.1)


def test_kmeans_is_reproducible_for_a_seed() -> None:
    rng = np.random.default_rng(1)
    descriptors = rng.random((200, 6)).astype(np.float32)
    first = build_vocabulary(descriptors, size=8, descriptor_type="test", seed=7)
    second = build_vocabulary(descriptors, size=8, descriptor_type="test", seed=7)
    assert np.array_equal(first.centers, second.centers)


def test_minibatch_kmeans_also_trains() -> None:
    rng = np.random.default_rng(2)
    descriptors = np.vstack(
        [rng.normal(0.0, 0.1, size=(100, 3)), rng.normal(5.0, 0.1, size=(100, 3))]
    ).astype(np.float32)
    vocabulary = build_vocabulary(
        descriptors, size=2, descriptor_type="test", method="minibatch_kmeans", seed=0
    )
    centers = vocabulary.centers[np.argsort(vocabulary.centers[:, 0])]
    assert np.allclose(centers[0], 0.0, atol=0.3)
    assert np.allclose(centers[1], 5.0, atol=0.3)


def test_training_metadata_is_recorded() -> None:
    rng = np.random.default_rng(3)
    vocabulary = build_vocabulary(
        rng.random((50, 4)).astype(np.float32), size=4, descriptor_type="sift", seed=5
    )
    assert vocabulary.seed == 5
    assert vocabulary.metadata["method"] == "kmeans"
    assert vocabulary.metadata["num_training_descriptors"] == "50"


def test_build_rejects_bad_arguments() -> None:
    descriptors = np.random.default_rng(4).random((10, 3)).astype(np.float32)
    with pytest.raises(ValueError, match="method"):
        build_vocabulary(descriptors, size=2, method="dbscan")
    with pytest.raises(ValueError, match="cannot learn"):
        build_vocabulary(descriptors, size=50)
    with pytest.raises(ValueError, match="positive"):
        build_vocabulary(descriptors, size=0)
    with pytest.raises(ValueError, match="non-finite"):
        build_vocabulary(np.full((10, 3), np.nan), size=2)


# ----------------------------------------------------------------------
# Assignment
# ----------------------------------------------------------------------


def test_assignment_hand_calculated() -> None:
    """centers = [[0,0],[10,10]]: [1,1] -> word 0, [9,9] -> word 1."""
    vocabulary = _vocabulary(np.zeros((2, 2), dtype=np.float32) + TWO_CENTERS)
    descriptors = np.array([[1.0, 1.0], [9.0, 9.0], [0.0, 0.0], [10.0, 10.0]], dtype=np.float32)

    word_ids = assign_words(descriptors, vocabulary)
    assert word_ids.tolist() == [0, 1, 0, 1]
    assert word_ids.dtype == np.int32


def test_assignment_ties_go_to_the_lowest_index() -> None:
    """[5,5] is equidistant from both centres; the documented rule picks word 0."""
    vocabulary = _vocabulary()
    word_ids = assign_words(np.array([[5.0, 5.0]], dtype=np.float32), vocabulary)
    assert word_ids.tolist() == [0]


def test_assignment_matches_a_brute_force_reference() -> None:
    """Cross-check the ||d||^2-dropping identity against explicit distances."""
    rng = np.random.default_rng(5)
    centers = rng.random((17, 9)).astype(np.float32)
    descriptors = rng.random((40, 9)).astype(np.float32)
    vocabulary = _vocabulary(centers, "test")

    expected = np.array(
        [
            int(np.argmin(np.sum((centers - descriptor) ** 2, axis=1)))
            for descriptor in descriptors
        ]
    )
    assert assign_words(descriptors, vocabulary).tolist() == expected.tolist()


@pytest.mark.parametrize("chunk_size", [1, 2, 7, 10_000])
def test_chunked_assignment_is_chunk_independent(chunk_size: int) -> None:
    rng = np.random.default_rng(6)
    vocabulary = _vocabulary(rng.random((11, 5)).astype(np.float32), "test")
    descriptors = rng.random((23, 5)).astype(np.float32)

    reference = assign_words(descriptors, vocabulary, chunk_size=1000)
    assert np.array_equal(assign_words(descriptors, vocabulary, chunk_size=chunk_size), reference)


def test_empty_descriptor_set_assigns_nothing() -> None:
    vocabulary = _vocabulary()
    word_ids = assign_words(np.zeros((0, 2), dtype=np.float32), vocabulary)
    assert word_ids.shape == (0,)
    assert word_ids.dtype == np.int32


def test_assignment_rejects_bad_arguments() -> None:
    vocabulary = _vocabulary()
    with pytest.raises(ValueError, match="chunk_size"):
        assign_words(np.zeros((2, 2)), vocabulary, chunk_size=0)
    with pytest.raises(ValueError, match="does not match"):
        assign_words(np.zeros((2, 5)), vocabulary)


def test_vocabulary_assign_method_matches_the_function() -> None:
    rng = np.random.default_rng(7)
    vocabulary = _vocabulary(rng.random((6, 4)).astype(np.float32), "test")
    descriptors = rng.random((12, 4)).astype(np.float32)
    assert np.array_equal(vocabulary.assign(descriptors), assign_words(descriptors, vocabulary))


# ----------------------------------------------------------------------
# Descriptor sampling
# ----------------------------------------------------------------------


def test_sampling_caps_the_total_and_is_reproducible() -> None:
    rng = np.random.default_rng(8)
    blocks = [rng.random((300, 5)).astype(np.float32) for _ in range(10)]

    sample = sample_descriptors(blocks, max_descriptors=500, seed=3)
    assert sample.shape == (500, 5)
    assert np.array_equal(sample, sample_descriptors(blocks, max_descriptors=500, seed=3))
    assert not np.array_equal(sample, sample_descriptors(blocks, max_descriptors=500, seed=4))


def test_sampling_returns_everything_when_under_the_cap() -> None:
    blocks = [np.arange(12, dtype=np.float32).reshape(4, 3), np.ones((2, 3), dtype=np.float32)]
    sample = sample_descriptors(blocks, max_descriptors=100, seed=0)
    assert sample.shape == (6, 3)
    assert np.array_equal(sample, np.vstack(blocks))


def test_sampled_rows_all_come_from_the_sources() -> None:
    rng = np.random.default_rng(9)
    blocks = [rng.random((50, 4)).astype(np.float32) for _ in range(6)]
    everything = {tuple(row) for row in np.vstack(blocks).tolist()}
    sample = sample_descriptors(blocks, max_descriptors=40, seed=1)
    assert all(tuple(row) in everything for row in sample.tolist())


def test_per_source_cap() -> None:
    blocks = [np.full((100, 2), value, dtype=np.float32) for value in range(5)]
    sample = sample_descriptors(blocks, max_descriptors=1000, max_per_source=10, seed=0)
    assert sample.shape == (50, 2)


def test_sampling_skips_empty_blocks_and_rejects_mixed_widths() -> None:
    blocks = [np.zeros((0, 4), dtype=np.float32), np.ones((3, 4), dtype=np.float32)]
    assert sample_descriptors(blocks, max_descriptors=10).shape == (3, 4)

    with pytest.raises(ValueError, match="do not mix descriptor types"):
        sample_descriptors(
            [np.ones((2, 128), dtype=np.float32), np.ones((2, 384), dtype=np.float32)],
            max_descriptors=10,
        )


def test_sampling_of_nothing() -> None:
    assert sample_descriptors([], max_descriptors=10).shape == (0, 0)
    assert sample_descriptors([], max_descriptors=10, descriptor_dim=128).shape == (0, 128)


def test_sampling_streams_lazily() -> None:
    """The sources are consumed as a generator, never materialised as a list."""
    produced = []

    def generator():
        for index in range(5):
            produced.append(index)
            yield np.full((10, 3), index, dtype=np.float32)

    sample = sample_descriptors(generator(), max_descriptors=20, seed=0)
    assert sample.shape == (20, 3)
    assert produced == [0, 1, 2, 3, 4]


def test_sampling_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        sample_descriptors([], max_descriptors=0)
    with pytest.raises(ValueError):
        sample_descriptors([], max_per_source=0)
    with pytest.raises(ValueError, match="must be"):
        sample_descriptors([np.zeros(5, dtype=np.float32)])


# ----------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------


def test_save_load_round_trip(tmp_path) -> None:
    rng = np.random.default_rng(10)
    original = VisualVocabulary(
        centers=rng.random((7, 12)).astype(np.float32),
        descriptor_type="opponentsift",
        seed=42,
        metadata={"method": "kmeans", "num_training_descriptors": "1234"},
    )
    path = save_vocabulary(original, tmp_path / "nested" / "vocab.npz")
    assert path.exists()

    restored = load_vocabulary(path)
    assert np.array_equal(restored.centers, original.centers)
    assert restored.centers.dtype == np.float32
    assert restored.descriptor_type == "opponentsift"
    assert restored.metric == "euclidean"
    assert restored.seed == 42
    assert restored.metadata == original.metadata


def test_save_load_without_a_seed(tmp_path) -> None:
    original = VisualVocabulary(centers=TWO_CENTERS, descriptor_type="sift", seed=None)
    restored = load_vocabulary(save_vocabulary(original, tmp_path / "v.npz"))
    assert restored.seed is None


def test_checkpoint_contains_no_pickled_objects(tmp_path) -> None:
    """allow_pickle=False must suffice, so the checkpoint stays portable."""
    original = VisualVocabulary(centers=TWO_CENTERS, descriptor_type="sift", seed=1)
    path = save_vocabulary(original, tmp_path / "v.npz")
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {
            "centers",
            "descriptor_type",
            "metric",
            "seed",
            "has_seed",
            "metadata",
        }


def test_restored_vocabulary_assigns_identically(tmp_path) -> None:
    rng = np.random.default_rng(11)
    vocabulary = build_vocabulary(
        rng.random((60, 5)).astype(np.float32), size=6, descriptor_type="sift", seed=0
    )
    descriptors = rng.random((25, 5)).astype(np.float32)
    restored = load_vocabulary(save_vocabulary(vocabulary, tmp_path / "v.npz"))
    assert np.array_equal(
        assign_words(descriptors, vocabulary), assign_words(descriptors, restored)
    )


def test_iter_descriptor_files(tmp_path) -> None:
    first = np.arange(6, dtype=np.float32).reshape(2, 3)
    second = np.ones((4, 3), dtype=np.float32)
    np.save(tmp_path / "a.npy", first)
    np.savez(tmp_path / "b.npz", descriptors=second)

    blocks = list(iter_descriptor_files([tmp_path / "a.npy", tmp_path / "b.npz"]))
    assert len(blocks) == 2
    assert np.array_equal(blocks[0], first)
    assert np.array_equal(blocks[1], second)

    sample = sample_descriptors(
        iter_descriptor_files([tmp_path / "a.npy", tmp_path / "b.npz"]), max_descriptors=100
    )
    assert sample.shape == (6, 3)
