"""Tests for the train-SVM CLI (training/train_svm.py).

Integration-level: the point is that the entry point reads a cached bundle,
trains one model per class and writes loadable checkpoints.  The kernel and the
solver are covered in tests/test_hik_svm.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from recognition.hik_svm import load_model
from training.train_svm import load_training_bundle, main


def _write_bundle(path, num_per_class: int = 6, seed: int = 0):
    """Three separable histogram modes, one class each, labels +1 / -1."""
    rng = np.random.default_rng(seed)
    modes = np.array([[0.9, 0.05, 0.05], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
    features = np.vstack(
        [np.tile(mode, (num_per_class, 1)) for mode in modes]
    ) + rng.random((3 * num_per_class, 3)) * 0.02
    class_names = ["cat", "dog", "car"]
    labels = np.full((3 * num_per_class, 3), -1, dtype=np.int32)
    for index in range(3):
        labels[index * num_per_class : (index + 1) * num_per_class, index] = 1
    np.savez(
        path,
        features=features.astype(np.float32),
        labels=labels,
        class_names=np.array(class_names),
    )
    return features.astype(np.float32), labels, class_names


def test_load_training_bundle(tmp_path) -> None:
    path = tmp_path / "bundle.npz"
    features, labels, class_names = _write_bundle(path)

    loaded_features, loaded_labels, loaded_names = load_training_bundle(path)
    assert np.allclose(loaded_features, features)
    assert np.array_equal(loaded_labels, labels)
    assert loaded_names == class_names


def test_bundle_validation(tmp_path) -> None:
    path = tmp_path / "bad.npz"
    np.savez(
        path,
        features=np.zeros((4, 3), dtype=np.float32),
        labels=np.ones((3, 2), dtype=np.int32),
        class_names=np.array(["a", "b"]),
    )
    with pytest.raises(ValueError, match="label rows"):
        load_training_bundle(path)


def test_trains_one_model_per_class(tmp_path, capsys) -> None:
    bundle = tmp_path / "bundle.npz"
    features, labels, class_names = _write_bundle(bundle)
    output = tmp_path / "svm"

    exit_code = main(["--features", str(bundle), "--output-dir", str(output)])
    assert exit_code == 0

    for index, class_name in enumerate(class_names):
        path = output / f"{class_name}.npz"
        assert path.exists()
        model = load_model(path)
        assert model.class_name == class_name
        assert model.feature_dimension == 3
        scores = model.decision_function(features)
        assert np.all(scores[labels[:, index] == 1] > 0.0)
        assert np.all(scores[labels[:, index] == -1] < 0.0)

    printed = capsys.readouterr().out
    assert "histogram intersection" in printed
    assert "Hard-negative mining" in printed  # states what was NOT done


def test_class_subset(tmp_path) -> None:
    bundle = tmp_path / "bundle.npz"
    _write_bundle(bundle)
    output = tmp_path / "svm"

    main(["--features", str(bundle), "--classes", "cat,car", "--output-dir", str(output)])
    assert (output / "cat.npz").exists()
    assert (output / "car.npz").exists()
    assert not (output / "dog.npz").exists()


def test_unknown_class_fails_clearly(tmp_path) -> None:
    bundle = tmp_path / "bundle.npz"
    _write_bundle(bundle)
    with pytest.raises(SystemExit, match="unknown class"):
        main(["--features", str(bundle), "--classes", "unicorn", "--output-dir", str(tmp_path)])


def test_weighted_kernel_requires_matching_dimensions(tmp_path) -> None:
    bundle = tmp_path / "bundle.npz"
    _write_bundle(bundle)
    with pytest.raises(SystemExit, match="weighted kernel needs"):
        main(
            [
                "--features", str(bundle),
                "--weighted",
                "--vocabulary-size", "4000",
                "--families", "3",
                "--output-dir", str(tmp_path),
            ]
        )


def test_weighted_training_end_to_end(tmp_path) -> None:
    """A bundle whose width matches 1 family x 30 cells x 2 words."""
    from recognition.spatial_pyramid import IJCV2013_PYRAMID

    vocabulary_size = 2
    dimension = IJCV2013_PYRAMID.num_cells * vocabulary_size
    rng = np.random.default_rng(1)
    positives = rng.random((6, dimension)) * 0.05
    positives[:, 0] += 0.9
    negatives = rng.random((6, dimension)) * 0.05
    negatives[:, 1] += 0.9
    features = np.vstack([positives, negatives]).astype(np.float32)
    labels = np.array([[1]] * 6 + [[-1]] * 6, dtype=np.int32)

    bundle = tmp_path / "weighted.npz"
    np.savez(bundle, features=features, labels=labels, class_names=np.array(["cat"]))
    output = tmp_path / "svm"

    main(
        [
            "--features", str(bundle),
            "--weighted",
            "--vocabulary-size", str(vocabulary_size),
            "--families", "1",
            "--output-dir", str(output),
        ]
    )
    model = load_model(output / "cat.npz")
    assert model.kernel_weights is not None
    assert model.kernel_weights.shape == (dimension,)
    scores = model.decision_function(features)
    assert np.all(scores[:6] > 0.0)
    assert np.all(scores[6:] < 0.0)


def test_c_is_recorded_in_the_checkpoint(tmp_path) -> None:
    bundle = tmp_path / "bundle.npz"
    _write_bundle(bundle)
    output = tmp_path / "svm"
    main(["--features", str(bundle), "--C", "5.0", "--classes", "cat", "--output-dir", str(output)])
    model = load_model(output / "cat.npz")
    assert model.metadata["C"] == "5.0"
    assert model.metadata["source"].endswith("bundle.npz")
