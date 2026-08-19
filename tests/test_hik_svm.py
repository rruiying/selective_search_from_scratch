"""Tests for the histogram-intersection kernel and the one-vs-rest SVM.

Source-derived facts under test:

* ICCV 2011 §4: "As classifier we employ a Support Vector Machine with a
  histogram intersection kernel"; IJCV 2013 §4 names the library (Shogun).
* TPAMI 2010 eq. (20) and the paragraph after it: spatial cells enter the kernel
  as separately weighted features (1 for the whole region, 1/4 per quarter).
"""

from __future__ import annotations

import numpy as np
import pytest

from recognition.hik_svm import (
    DEFAULT_CHUNK_SIZE,
    HIKSVMModel,
    histogram_intersection,
    histogram_intersection_matrix,
    load_model,
    save_model,
    spatial_kernel_weights,
    train_hik_svm,
    train_one_vs_rest,
)
from recognition.spatial_pyramid import SpatialLevel, SpatialPyramid

TINY_PYRAMID = SpatialPyramid((SpatialLevel(1, 1), SpatialLevel(2, 2)))


def _separable_data(seed: int = 0, count: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Two histogram clusters that histogram intersection separates cleanly."""
    rng = np.random.default_rng(seed)
    positives = np.tile(np.array([0.8, 0.1, 0.1]), (count, 1)) + rng.random((count, 3)) * 0.03
    negatives = np.tile(np.array([0.1, 0.1, 0.8]), (count, 1)) + rng.random((count, 3)) * 0.03
    features = np.vstack([positives, negatives]).astype(np.float32)
    labels = np.array([1] * count + [-1] * count, dtype=np.int32)
    return features, labels


# ----------------------------------------------------------------------
# Histogram intersection
# ----------------------------------------------------------------------


def test_histogram_intersection_hand_calculated() -> None:
    """x = [0.5, 0.5, 0], y = [0.25, 0.5, 0.25] -> min = [0.25, 0.5, 0] -> 0.75."""
    x = np.array([0.5, 0.5, 0.0])
    y = np.array([0.25, 0.5, 0.25])
    assert histogram_intersection(x, y) == pytest.approx(0.75)


def test_histogram_intersection_properties() -> None:
    rng = np.random.default_rng(1)
    x = rng.random(20)
    y = rng.random(20)

    assert histogram_intersection(x, y) == pytest.approx(histogram_intersection(y, x))
    assert histogram_intersection(x, x) == pytest.approx(x.sum())  # self-kernel
    assert histogram_intersection(x, np.zeros(20)) == pytest.approx(0.0)
    # For L1-normalised histograms the kernel lies in [0, 1].
    normalized_x, normalized_y = x / x.sum(), y / y.sum()
    assert 0.0 <= histogram_intersection(normalized_x, normalized_y) <= 1.0


def test_histogram_intersection_rejects_mismatched_lengths() -> None:
    with pytest.raises(ValueError):
        histogram_intersection(np.zeros(3), np.zeros(4))


def test_kernel_matrix_hand_calculated() -> None:
    features_a = np.array([[0.5, 0.5, 0.0], [1.0, 0.0, 0.0]])
    features_b = np.array([[0.25, 0.5, 0.25], [0.0, 0.0, 1.0]])

    kernel = histogram_intersection_matrix(features_a, features_b)
    assert kernel.shape == (2, 2)
    assert kernel[0, 0] == pytest.approx(0.75)  # 0.25 + 0.5 + 0
    assert kernel[0, 1] == pytest.approx(0.0)
    assert kernel[1, 0] == pytest.approx(0.25)
    assert kernel[1, 1] == pytest.approx(0.0)


def test_kernel_matrix_is_symmetric_on_the_gram_case() -> None:
    rng = np.random.default_rng(2)
    features = rng.random((9, 7))
    gram = histogram_intersection_matrix(features, features)
    assert np.allclose(gram, gram.T)
    assert np.allclose(np.diag(gram), features.sum(axis=1))


@pytest.mark.parametrize("chunk_size", [1, 3, 10_000])
def test_kernel_matrix_is_chunk_independent(chunk_size: int) -> None:
    rng = np.random.default_rng(3)
    features_a = rng.random((13, 5))
    features_b = rng.random((7, 5))
    reference = histogram_intersection_matrix(features_a, features_b, chunk_size=1000)
    assert np.allclose(
        histogram_intersection_matrix(features_a, features_b, chunk_size=chunk_size),
        reference,
    )


def test_kernel_matrix_rejects_invalid_features() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        histogram_intersection_matrix(np.array([[-1.0, 2.0]]), np.array([[1.0, 1.0]]))
    with pytest.raises(ValueError, match="non-finite"):
        histogram_intersection_matrix(np.array([[np.nan, 2.0]]), np.array([[1.0, 1.0]]))
    with pytest.raises(ValueError, match="widths disagree"):
        histogram_intersection_matrix(np.zeros((2, 3)), np.zeros((2, 4)))
    with pytest.raises(ValueError, match="chunk_size"):
        histogram_intersection_matrix(np.zeros((2, 3)), np.zeros((2, 3)), chunk_size=0)


def test_empty_matrices() -> None:
    assert histogram_intersection_matrix(np.zeros((0, 4)), np.zeros((3, 4))).shape == (0, 3)
    assert histogram_intersection_matrix(np.zeros((3, 4)), np.zeros((0, 4))).shape == (3, 0)


# ----------------------------------------------------------------------
# Spatial weighting
# ----------------------------------------------------------------------


def test_spatial_kernel_weights_expand_cell_weights() -> None:
    """1x1 + 2x2 with V=2: weights [1,1] then [0.25]*8."""
    weights = spatial_kernel_weights(TINY_PYRAMID, vocabulary_size=2)
    assert weights.shape == (5 * 2,)
    assert weights[:2].tolist() == [1.0, 1.0]
    assert np.allclose(weights[2:], 0.25)


def test_spatial_kernel_weights_tile_across_families() -> None:
    weights = spatial_kernel_weights(TINY_PYRAMID, vocabulary_size=2, num_families=3)
    assert weights.shape == (3 * 5 * 2,)
    assert np.array_equal(weights[:10], weights[10:20])
    assert np.array_equal(weights[:10], weights[20:30])


def test_weighted_kernel_hand_calculated() -> None:
    """Two features over 1x1 + 2x2 with V=2, worked out cell by cell.

        x = whole [0.5, 0.5] | TL [1, 0] | TR [0, 1] | BL [0, 0] | BR [0, 0]
        y = whole [0.5, 0.5] | TL [0, 1] | TR [0, 1] | BL [0, 0] | BR [0, 0]

        cell 0 (w=1)    : min -> 0.5 + 0.5 = 1.0     -> 1.00 * 1    = 1.00
        cell 1 (w=0.25) : min -> 0   + 0   = 0.0     -> 0.00 * 0.25 = 0.00
        cell 2 (w=0.25) : min -> 0   + 1   = 1.0     -> 1.00 * 0.25 = 0.25
        cells 3, 4      : 0
        total                                                        1.25
    """
    x = np.array([0.5, 0.5, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    y = np.array([0.5, 0.5, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    weights = spatial_kernel_weights(TINY_PYRAMID, vocabulary_size=2)

    assert histogram_intersection(x, y, weights) == pytest.approx(1.25)
    # Unweighted, the same pair scores 1.0 + 0.0 + 1.0 = 2.0.
    assert histogram_intersection(x, y) == pytest.approx(2.0)

    matrix = histogram_intersection_matrix(x[None, :], y[None, :], weights)
    assert matrix[0, 0] == pytest.approx(1.25)


def test_weighted_kernel_equals_the_sum_over_cells() -> None:
    """The per-dimension weight vector is exactly sum_cells w_c * HIK(x_c, y_c)."""
    rng = np.random.default_rng(4)
    vocabulary_size = 3
    x = rng.random(TINY_PYRAMID.num_cells * vocabulary_size)
    y = rng.random(TINY_PYRAMID.num_cells * vocabulary_size)
    weights = spatial_kernel_weights(TINY_PYRAMID, vocabulary_size)

    by_cell = 0.0
    for cell, cell_weight in enumerate(TINY_PYRAMID.cell_weights):
        start = cell * vocabulary_size
        stop = start + vocabulary_size
        by_cell += cell_weight * histogram_intersection(x[start:stop], y[start:stop])

    assert histogram_intersection(x, y, weights) == pytest.approx(by_cell)


def test_weight_validation() -> None:
    with pytest.raises(ValueError):
        spatial_kernel_weights(TINY_PYRAMID, 2, num_families=0)
    with pytest.raises(ValueError, match="weights have length"):
        histogram_intersection(np.zeros(4), np.zeros(4), np.zeros(3))
    with pytest.raises(ValueError, match="weights have length"):
        histogram_intersection_matrix(np.zeros((1, 4)), np.zeros((1, 4)), np.zeros(3))


def test_family_concatenation_equals_summed_per_family_kernels() -> None:
    """One HIK over concatenated families == the sum of the per-family HIKs."""
    rng = np.random.default_rng(5)
    sift_x, sift_y = rng.random(6), rng.random(6)
    colour_x, colour_y = rng.random(6), rng.random(6)

    combined = histogram_intersection(
        np.concatenate([sift_x, colour_x]), np.concatenate([sift_y, colour_y])
    )
    separate = histogram_intersection(sift_x, sift_y) + histogram_intersection(
        colour_x, colour_y
    )
    assert combined == pytest.approx(separate)


# ----------------------------------------------------------------------
# SVM training
# ----------------------------------------------------------------------


def test_svm_separates_toy_histograms_by_margin() -> None:
    features, labels = _separable_data()
    model = train_hik_svm(features, labels, "toy")

    scores = model.decision_function(features)
    assert scores.shape == (features.shape[0],)
    assert np.all(scores[labels == 1] > 0.0)
    assert np.all(scores[labels == -1] < 0.0)
    # Held-out points of each mode fall on the right side too.
    assert model.decision_function(np.array([[0.82, 0.09, 0.09]], dtype=np.float32))[0] > 0
    assert model.decision_function(np.array([[0.09, 0.09, 0.82]], dtype=np.float32))[0] < 0


def test_predict_matches_the_sign_of_the_decision_function() -> None:
    features, labels = _separable_data(seed=6)
    model = train_hik_svm(features, labels, "toy")
    predictions = model.predict(features)
    assert predictions.tolist() == labels.tolist()
    assert np.array_equal(predictions, np.where(model.decision_function(features) > 0, 1, -1))


def test_model_metadata_and_shape() -> None:
    features, labels = _separable_data(seed=7)
    model = train_hik_svm(features, labels, "cat", C=2.0)

    assert model.class_name == "cat"
    assert model.feature_dimension == 3
    assert model.num_support_vectors >= 2
    assert model.support_features.shape == (model.num_support_vectors, 3)
    assert model.dual_coefficients.shape == (model.num_support_vectors,)
    assert model.metadata["C"] == "2.0"
    assert model.metadata["num_positives"] == "12"
    assert model.metadata["num_negatives"] == "12"
    assert "cat" in model.describe()


def test_weighted_training_runs_and_scores() -> None:
    rng = np.random.default_rng(8)
    vocabulary_size = 2
    dimension = TINY_PYRAMID.num_cells * vocabulary_size
    positives = rng.random((8, dimension)) * 0.1
    positives[:, :2] += 0.9
    negatives = rng.random((8, dimension)) * 0.1
    negatives[:, 2:4] += 0.9
    features = np.vstack([positives, negatives]).astype(np.float32)
    labels = np.array([1] * 8 + [-1] * 8, dtype=np.int32)
    weights = spatial_kernel_weights(TINY_PYRAMID, vocabulary_size)

    model = train_hik_svm(features, labels, "weighted", kernel_weights=weights)
    scores = model.decision_function(features)
    assert model.kernel_weights is not None
    assert np.all(scores[labels == 1] > 0.0)
    assert np.all(scores[labels == -1] < 0.0)


def test_decision_function_is_chunk_independent() -> None:
    features, labels = _separable_data(seed=9)
    model = train_hik_svm(features, labels, "toy")
    reference = model.decision_function(features, chunk_size=DEFAULT_CHUNK_SIZE)
    assert np.allclose(model.decision_function(features, chunk_size=1), reference)


def test_decision_function_edge_cases() -> None:
    features, labels = _separable_data(seed=10)
    model = train_hik_svm(features, labels, "toy")

    assert model.decision_function(np.zeros((0, 3), dtype=np.float32)).shape == (0,)
    # An all-zero histogram is valid input: K(0, sv) = 0, so the score is the bias.
    assert model.decision_function(np.zeros((1, 3), dtype=np.float32))[0] == pytest.approx(
        model.intercept
    )
    with pytest.raises(ValueError, match="model expects"):
        model.decision_function(np.zeros((1, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="non-negative"):
        model.decision_function(np.array([[-0.1, 0.0, 0.0]], dtype=np.float32))


def test_training_validation() -> None:
    features, labels = _separable_data(seed=11)
    with pytest.raises(ValueError, match="both positive and negative"):
        train_hik_svm(features, np.ones_like(labels), "toy")
    with pytest.raises(ValueError, match="labels must be"):
        train_hik_svm(features, np.zeros_like(labels), "toy")
    with pytest.raises(ValueError, match="feature rows but"):
        train_hik_svm(features, labels[:-1], "toy")
    with pytest.raises(ValueError, match="empty training set"):
        train_hik_svm(np.zeros((0, 3)), np.zeros((0,)), "toy")


def test_model_construction_validation() -> None:
    with pytest.raises(ValueError, match="support_features must be"):
        HIKSVMModel("c", np.zeros(3), np.zeros(3), 0.0, 3)
    with pytest.raises(ValueError, match="dual coefficients"):
        HIKSVMModel("c", np.zeros((3, 4)), np.zeros(2), 0.0, 4)
    with pytest.raises(ValueError, match="feature_dimension"):
        HIKSVMModel("c", np.zeros((3, 4)), np.zeros(3), 0.0, 5)


# ----------------------------------------------------------------------
# One-vs-rest
# ----------------------------------------------------------------------


def test_one_vs_rest_trains_one_model_per_class() -> None:
    rng = np.random.default_rng(12)
    features = np.vstack(
        [
            np.tile([0.9, 0.05, 0.05], (6, 1)),
            np.tile([0.05, 0.9, 0.05], (6, 1)),
            np.tile([0.05, 0.05, 0.9], (6, 1)),
        ]
    ) + rng.random((18, 3)) * 0.02
    features = features.astype(np.float32)
    labels = {
        "cat": np.array([1] * 6 + [-1] * 12, dtype=np.int32),
        "dog": np.array([-1] * 6 + [1] * 6 + [-1] * 6, dtype=np.int32),
        "car": np.array([-1] * 12 + [1] * 6, dtype=np.int32),
    }

    models = train_one_vs_rest(features, labels)

    assert list(models) == ["cat", "dog", "car"]
    for class_name, model in models.items():
        scores = model.decision_function(features)
        assert np.all(scores[labels[class_name] == 1] > 0.0)
        assert np.all(scores[labels[class_name] == -1] < 0.0)
    # Each classifier is binary and independent: no shared softmax.
    stacked = np.stack([models[name].decision_function(features) for name in models])
    assert stacked.shape == (3, 18)
    assert not np.allclose(stacked.sum(axis=0), 1.0)


def test_one_vs_rest_requires_classes() -> None:
    with pytest.raises(ValueError, match="no classes"):
        train_one_vs_rest(np.zeros((2, 3)), {})


# ----------------------------------------------------------------------
# Checkpoints
# ----------------------------------------------------------------------


def test_save_load_round_trip(tmp_path) -> None:
    features, labels = _separable_data(seed=13)
    weights = np.linspace(0.5, 1.5, 3)
    model = train_hik_svm(features, labels, "cat", kernel_weights=weights, C=3.0)

    path = save_model(model, tmp_path / "models" / "cat.npz")
    restored = load_model(path)

    assert restored.class_name == "cat"
    assert restored.feature_dimension == 3
    assert np.array_equal(restored.support_features, model.support_features)
    assert np.array_equal(restored.dual_coefficients, model.dual_coefficients)
    assert restored.intercept == pytest.approx(model.intercept)
    assert restored.kernel_weights is not None
    assert np.allclose(restored.kernel_weights, weights)
    assert restored.metadata == model.metadata
    # The point of the checkpoint: identical scores.
    assert np.allclose(restored.decision_function(features), model.decision_function(features))


def test_save_load_without_kernel_weights(tmp_path) -> None:
    features, labels = _separable_data(seed=14)
    model = train_hik_svm(features, labels, "dog")
    restored = load_model(save_model(model, tmp_path / "dog.npz"))
    assert restored.kernel_weights is None
    assert np.allclose(restored.decision_function(features), model.decision_function(features))


def test_checkpoint_has_no_pickled_estimator(tmp_path) -> None:
    """Unlike a joblib dump, the checkpoint is arrays plus JSON only."""
    features, labels = _separable_data(seed=15)
    path = save_model(train_hik_svm(features, labels, "cat"), tmp_path / "cat.npz")
    with np.load(path, allow_pickle=False) as data:
        assert set(data.files) == {
            "class_name",
            "support_features",
            "dual_coefficients",
            "intercept",
            "feature_dimension",
            "has_kernel_weights",
            "kernel_weights",
            "metadata",
        }


def test_decision_function_is_not_the_proposal_priority() -> None:
    """Phase 6 priority: lower is better, no classifier. Here: higher is better."""
    from selective_search.proposals import Proposal
    from selective_search.region import BBox

    proposal = Proposal(
        bbox=BBox(0, 0, 4, 4),
        priority=0.03,
        hierarchy_position=1,
        region_id=7,
        strategy_id="s",
        is_initial_region=False,
    )
    features, labels = _separable_data(seed=16)
    model = train_hik_svm(features, labels, "toy")
    score = float(model.decision_function(features[:1])[0])

    # Different meaning, different direction, never comparable.
    assert proposal.priority > 0  # a ranking key
    assert score > 0  # a class-conditional margin
    assert "priority" not in model.metadata
