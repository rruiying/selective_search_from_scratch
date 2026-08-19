"""Tests for the build-vocabulary CLI (training/build_vocabulary.py).

These are integration tests over tiny inputs: the point is that the entry point
wires the sources, the sampling protocol, k-means and the checkpoint together,
not that k-means works (that is covered in tests/test_vocabulary.py).
"""

from __future__ import annotations

import numpy as np
import pytest

from recognition.vocabulary import load_vocabulary
from training.build_vocabulary import iter_image_descriptors, main


def _write_images(directory, count: int = 3, size: int = 40) -> list:
    from PIL import Image

    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    paths = []
    for index in range(count):
        array = rng.integers(0, 256, size=(size, size, 3)).astype(np.uint8)
        path = directory / f"image_{index}.png"
        Image.fromarray(array).save(path)
        paths.append(path)
    return paths


def test_builds_a_vocabulary_from_images(tmp_path, capsys) -> None:
    image_dir = tmp_path / "images"
    _write_images(image_dir)
    output = tmp_path / "vocab" / "sift.npz"

    exit_code = main(
        [
            "--image-dir",
            str(image_dir),
            "--descriptor",
            "sift",
            "--size",
            "8",
            "--max-descriptors",
            "200",
            "--step",
            "8",
            "--output",
            str(output),
        ]
    )

    assert exit_code == 0
    assert output.exists()
    vocabulary = load_vocabulary(output)
    assert vocabulary.size == 8
    assert vocabulary.descriptor_dim == 128
    assert vocabulary.descriptor_type == "sift"

    printed = capsys.readouterr().out
    assert "vocabulary size   : 8" in printed
    assert "centers             : (8, 128)" in printed


def test_builds_a_colour_vocabulary_with_the_right_dimension(tmp_path) -> None:
    image_dir = tmp_path / "images"
    _write_images(image_dir, count=2)
    output = tmp_path / "opponent.npz"

    main(
        [
            "--image-dir", str(image_dir),
            "--descriptor", "opponentsift",
            "--size", "4",
            "--max-descriptors", "100",
            "--step", "8",
            "--output", str(output),
        ]
    )
    vocabulary = load_vocabulary(output)
    assert vocabulary.descriptor_dim == 384
    assert vocabulary.descriptor_type == "opponentsift"


def test_builds_from_a_cached_descriptor_directory(tmp_path) -> None:
    """The core code consumes any iterable of blocks, so a cache works unchanged."""
    cache = tmp_path / "cache"
    cache.mkdir()
    rng = np.random.default_rng(1)
    for index in range(3):
        np.save(cache / f"block_{index}.npy", rng.random((50, 16)).astype(np.float32))
    output = tmp_path / "cached.npz"

    main(
        [
            "--descriptor-dir", str(cache),
            "--descriptor", "sift",
            "--size", "6",
            "--max-descriptors", "120",
            "--output", str(output),
        ]
    )
    vocabulary = load_vocabulary(output)
    assert vocabulary.size == 6
    assert vocabulary.descriptor_dim == 16


def test_seed_makes_the_run_reproducible(tmp_path) -> None:
    image_dir = tmp_path / "images"
    _write_images(image_dir, count=2)

    paths = []
    for run in range(2):
        output = tmp_path / f"run_{run}.npz"
        main(
            [
                "--image-dir", str(image_dir),
                "--descriptor", "sift",
                "--size", "5",
                "--max-descriptors", "150",
                "--step", "8",
                "--seed", "3",
                "--output", str(output),
            ]
        )
        paths.append(output)

    first = load_vocabulary(paths[0])
    second = load_vocabulary(paths[1])
    assert np.array_equal(first.centers, second.centers)


def test_too_few_descriptors_fails_clearly(tmp_path) -> None:
    image_dir = tmp_path / "images"
    _write_images(image_dir, count=1, size=20)

    with pytest.raises(SystemExit, match="visual words requested"):
        main(
            [
                "--image-dir", str(image_dir),
                "--descriptor", "sift",
                "--size", "5000",
                "--max-descriptors", "50",
                "--step", "8",
                "--output", str(tmp_path / "v.npz"),
            ]
        )


def test_empty_source_directory_fails_clearly(tmp_path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(SystemExit, match="no files with suffixes"):
        main(["--image-dir", str(empty), "--output", str(tmp_path / "v.npz")])


def test_iter_image_descriptors_yields_one_block_per_image(tmp_path) -> None:
    paths = _write_images(tmp_path / "images", count=3)
    blocks = list(
        iter_image_descriptors(paths, "sift", step=8, support_size=16, sigma=1.2)
    )
    assert len(blocks) == 3
    assert all(block.shape[1] == 128 for block in blocks)
    assert all(block.shape[0] > 0 for block in blocks)
