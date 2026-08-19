"""Tests for exact-duplicate proposal removal (BoxRemoveDuplicates.m behaviour)."""

from __future__ import annotations

import numpy as np
import pytest

from detection.duplicate_removal import remove_duplicate_boxes, unique_box_indices


def test_keeps_the_first_occurrence_and_preserves_order() -> None:
    boxes = np.array(
        [
            [0, 0, 2, 2],
            [5, 5, 7, 7],
            [0, 0, 2, 2],  # duplicate of index 0
            [1, 1, 3, 3],
            [5, 5, 7, 7],  # duplicate of index 1
        ],
        dtype=np.int32,
    )
    unique, kept = remove_duplicate_boxes(boxes)

    assert kept.tolist() == [0, 1, 3]
    assert unique.tolist() == [[0, 0, 2, 2], [5, 5, 7, 7], [1, 1, 3, 3]]


def test_no_duplicates_leaves_everything() -> None:
    boxes = np.array([[0, 0, 1, 1], [1, 1, 2, 2], [2, 2, 3, 3]], dtype=np.int32)
    unique, kept = remove_duplicate_boxes(boxes)
    assert kept.tolist() == [0, 1, 2]
    assert np.array_equal(unique, boxes)


def test_all_identical_collapses_to_one() -> None:
    boxes = np.tile(np.array([[3, 4, 9, 10]], dtype=np.int32), (5, 1))
    unique, kept = remove_duplicate_boxes(boxes)
    assert kept.tolist() == [0]
    assert unique.shape == (1, 4)


def test_empty_input() -> None:
    unique, kept = remove_duplicate_boxes(np.zeros((0, 4), dtype=np.int32))
    assert unique.shape == (0, 4)
    assert kept.shape == (0,)


def test_overlapping_but_distinct_boxes_are_all_kept() -> None:
    """This is exact-duplicate removal, not NMS: high overlap is not suppression."""
    boxes = np.array(
        [[0, 0, 100, 100], [0, 0, 99, 100], [1, 0, 100, 100]], dtype=np.int32
    )
    unique, kept = remove_duplicate_boxes(boxes)
    assert kept.tolist() == [0, 1, 2]  # ~98% IoU, still three distinct boxes
    assert unique.shape == (3, 4)


def test_indices_can_filter_parallel_metadata() -> None:
    boxes = np.array([[0, 0, 2, 2], [0, 0, 2, 2], [4, 4, 6, 6]], dtype=np.int32)
    scores = np.array([0.1, 0.9, 0.5])
    kept = unique_box_indices(boxes)
    assert kept.tolist() == [0, 2]
    # The *first* copy survives regardless of any parallel value, because the
    # ranking already happened before deduplication.
    assert scores[kept].tolist() == [0.1, 0.5]


def test_rejects_malformed_boxes() -> None:
    with pytest.raises(ValueError):
        unique_box_indices(np.array([[5, 0, 2, 3]], dtype=np.int32))
