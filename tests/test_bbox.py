"""Tests for the array-level box geometry and the VOC conversion.

Internal convention under test: ``[x1, y1, x2, y2)``, zero-based, upper bound
exclusive.  VOC: ``[xmin, ymin, xmax, ymax]``, one-based, fully inclusive.
"""

from __future__ import annotations

import numpy as np
import pytest

from detection.bbox import (
    bboxes_from_boxes,
    box_area,
    box_height,
    box_union,
    box_width,
    boxes_from_bboxes,
    filter_boxes_by_min_size,
    from_voc,
    to_voc,
    validate_boxes,
)
from selective_search.region import BBox


def test_validate_accepts_and_normalises_dtype() -> None:
    boxes = np.array([[0, 0, 2, 3], [4, 7, 5, 8]], dtype=np.int64)
    validated = validate_boxes(boxes)
    assert validated.dtype == np.int32
    assert validated.shape == (2, 4)


def test_validate_accepts_empty() -> None:
    empty = np.zeros((0, 4), dtype=np.int32)
    assert validate_boxes(empty).shape == (0, 4)


def test_validate_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        validate_boxes(np.zeros((3, 3), dtype=np.int32))
    with pytest.raises(TypeError):
        validate_boxes(np.zeros((2, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="empty or inverted"):
        validate_boxes(np.array([[5, 0, 5, 3]], dtype=np.int32))  # zero width
    with pytest.raises(ValueError, match="empty or inverted"):
        validate_boxes(np.array([[5, 0, 2, 3]], dtype=np.int32))  # inverted
    with pytest.raises(ValueError, match="negative"):
        validate_boxes(np.array([[-1, 0, 2, 3]], dtype=np.int32))


def test_width_height_area() -> None:
    boxes = np.array([[4, 7, 5, 8], [0, 0, 10, 3]], dtype=np.int32)
    assert box_width(boxes).tolist() == [1, 10]
    assert box_height(boxes).tolist() == [1, 3]
    assert box_area(boxes).tolist() == [1, 30]
    assert box_area(boxes).dtype == np.int64


def test_single_pixel_box_covers_exactly_one_pixel() -> None:
    box = np.array([[0, 0, 1, 1]], dtype=np.int32)
    assert box_width(box).tolist() == [1]
    assert box_height(box).tolist() == [1]
    assert box_area(box).tolist() == [1]


def test_box_union_matches_the_bbox_method() -> None:
    a = np.array([[2, 3, 5, 9], [0, 0, 1, 1]], dtype=np.int32)
    b = np.array([[4, 1, 11, 6], [4, 7, 5, 8]], dtype=np.int32)
    union = box_union(a, b)
    assert union.tolist() == [[2, 1, 11, 9], [0, 0, 5, 8]]
    assert union[0].tolist() == list(BBox(2, 3, 5, 9).union(BBox(4, 1, 11, 6)).as_tuple())


def test_box_union_rejects_mismatched_shapes() -> None:
    with pytest.raises(ValueError):
        box_union(
            np.array([[0, 0, 1, 1]], dtype=np.int32),
            np.array([[0, 0, 1, 1], [1, 1, 2, 2]], dtype=np.int32),
        )


def test_bbox_round_trip() -> None:
    bboxes = [BBox(4, 7, 5, 8), BBox(0, 0, 10, 3)]
    boxes = boxes_from_bboxes(bboxes)
    assert boxes.shape == (2, 4)
    assert boxes.dtype == np.int32
    assert bboxes_from_boxes(boxes) == bboxes
    assert boxes_from_bboxes([]).shape == (0, 4)


def test_filter_by_min_size() -> None:
    boxes = np.array(
        [[0, 0, 20, 20], [0, 0, 19, 30], [5, 5, 25, 26], [0, 0, 1, 1]], dtype=np.int32
    )
    kept = filter_boxes_by_min_size(boxes, 20)
    assert kept.tolist() == [0, 2]  # 19-wide and 1x1 boxes are dropped
    assert filter_boxes_by_min_size(boxes, 0).tolist() == [0, 1, 2, 3]


# ----------------------------------------------------------------------
# VOC conversion
# ----------------------------------------------------------------------


def test_voc_conversion_of_a_single_pixel_at_the_origin() -> None:
    """Internal [0,0,1,1) is one pixel; VOC writes that as [1,1,1,1]."""
    internal = np.array([[0, 0, 1, 1]], dtype=np.int32)
    voc = to_voc(internal)
    assert voc.tolist() == [[1, 1, 1, 1]]
    # VOC width is inclusive: xmax - xmin + 1 == 1.
    assert voc[0, 2] - voc[0, 0] + 1 == 1
    assert from_voc(voc).tolist() == internal.tolist()


def test_voc_conversion_of_an_offset_pixel() -> None:
    internal = np.array([[4, 7, 5, 8]], dtype=np.int32)
    assert to_voc(internal).tolist() == [[5, 8, 5, 8]]
    assert from_voc(to_voc(internal)).tolist() == internal.tolist()


def test_voc_conversion_preserves_extent() -> None:
    internal = np.array([[10, 20, 40, 50]], dtype=np.int32)
    voc = to_voc(internal)
    assert voc.tolist() == [[11, 21, 40, 50]]
    voc_width = voc[0, 2] - voc[0, 0] + 1
    voc_height = voc[0, 3] - voc[0, 1] + 1
    assert voc_width == box_width(internal)[0] == 30
    assert voc_height == box_height(internal)[0] == 30


def test_voc_round_trip_on_many_boxes() -> None:
    rng = np.random.default_rng(0)
    x1 = rng.integers(0, 50, size=20)
    y1 = rng.integers(0, 50, size=20)
    internal = np.stack(
        [x1, y1, x1 + rng.integers(1, 20, size=20), y1 + rng.integers(1, 20, size=20)], axis=1
    ).astype(np.int32)
    assert np.array_equal(from_voc(to_voc(internal)), internal)


def test_voc_conversion_rejects_malformed_voc_boxes() -> None:
    with pytest.raises(ValueError):
        from_voc(np.array([[0, 1, 5, 5]], dtype=np.int32))  # xmin = 0 is not 1-based
    with pytest.raises(ValueError):
        from_voc(np.array([[5, 1, 2, 5]], dtype=np.int32))  # xmax < xmin
    with pytest.raises(TypeError):
        from_voc(np.array([[1.0, 1.0, 2.0, 2.0]], dtype=np.float64))


def test_voc_conversion_of_empty_arrays() -> None:
    empty = np.zeros((0, 4), dtype=np.int32)
    assert to_voc(empty).shape == (0, 4)
    assert from_voc(empty).shape == (0, 4)
