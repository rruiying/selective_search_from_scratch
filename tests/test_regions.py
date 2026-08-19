"""Tests for Phase 2 region construction and the bounding-box convention.

Every label map here is written out by hand so the expected sizes and boxes can
be read straight off the page.

Bounding-box convention under test: ``[x1, y1, x2, y2)`` with inclusive lower
and **exclusive** upper bounds, x = column, y = row, zero-based.
"""

from __future__ import annotations

import numpy as np
import pytest

from selective_search.region import BBox, Region, bbox_union, build_regions


# ----------------------------------------------------------------------
# BBox: convention and geometry helpers
# ----------------------------------------------------------------------


def test_single_pixel_box_has_exclusive_upper_bounds() -> None:
    box = BBox.from_pixel(x=4, y=7)
    assert box.as_tuple() == (4, 7, 5, 8)
    assert box.width == 1
    assert box.height == 1
    assert box.area == 1


def test_box_geometry() -> None:
    box = BBox(2, 3, 7, 9)
    assert box.width == 5
    assert box.height == 6
    assert box.area == 30
    assert box.as_array().tolist() == [2, 3, 7, 9]
    assert box.as_array().dtype == np.int32


def test_empty_and_negative_boxes_are_rejected() -> None:
    with pytest.raises(ValueError):
        BBox(3, 0, 3, 5)  # zero width: x2 must be strictly greater than x1
    with pytest.raises(ValueError):
        BBox(0, 5, 4, 5)  # zero height
    with pytest.raises(ValueError):
        BBox(4, 0, 2, 5)  # inverted
    with pytest.raises(ValueError):
        BBox(-1, 0, 2, 5)  # negative origin


def test_bbox_union_takes_mins_and_maxes() -> None:
    a = BBox(2, 3, 5, 9)
    b = BBox(4, 1, 11, 6)
    expected = (min(2, 4), min(3, 1), max(5, 11), max(9, 6))
    assert a.union(b).as_tuple() == expected == (2, 1, 11, 9)
    # The free function and the method agree, and the union is symmetric.
    assert bbox_union(a, b) == a.union(b) == b.union(a)


def test_bbox_union_of_two_adjacent_pixels_has_the_right_extent() -> None:
    union = BBox.from_pixel(4, 7).union(BBox.from_pixel(5, 7))
    assert union.as_tuple() == (4, 7, 6, 8)
    assert union.width == 2 and union.height == 1 and union.area == 2


def test_bbox_union_is_idempotent_and_does_not_mutate() -> None:
    box = BBox(1, 2, 3, 4)
    assert box.union(box) == box
    assert box.as_tuple() == (1, 2, 3, 4)


# ----------------------------------------------------------------------
# Region record
# ----------------------------------------------------------------------


def test_region_rejects_impossible_sizes() -> None:
    with pytest.raises(ValueError):
        Region(id=0, size=0, bbox=BBox(0, 0, 1, 1))
    with pytest.raises(ValueError):
        # 5 pixels cannot fit in a 2x2 box.
        Region(id=0, size=5, bbox=BBox(0, 0, 2, 2))


def test_region_descriptor_fields_are_unset_in_phase_2() -> None:
    region = Region(id=3, size=4, bbox=BBox(0, 0, 2, 2))
    assert region.color_hist is None
    assert region.texture_hist is None
    assert region.fill_ratio == 1.0


# ----------------------------------------------------------------------
# build_regions on hand-written label maps
# ----------------------------------------------------------------------


def test_case_a_single_region() -> None:
    """0 0
    0 0
    """
    label_map = np.zeros((2, 2), dtype=np.int32)
    regions = build_regions(label_map)

    assert list(regions) == [0]
    assert regions[0].size == 4
    assert regions[0].bbox.as_tuple() == (0, 0, 2, 2)


def test_case_b_vertical_split() -> None:
    """0 1
    0 1
    """
    label_map = np.array([[0, 1], [0, 1]], dtype=np.int32)
    regions = build_regions(label_map)

    assert list(regions) == [0, 1]
    assert regions[0].size == 2
    assert regions[1].size == 2
    assert regions[0].bbox.as_tuple() == (0, 0, 1, 2)  # column 0, both rows
    assert regions[1].bbox.as_tuple() == (1, 0, 2, 2)  # column 1, both rows


def test_case_c_irregular_shapes() -> None:
    """0 0 1
    0 2 1
    2 2 1
    """
    label_map = np.array([[0, 0, 1], [0, 2, 1], [2, 2, 1]], dtype=np.int32)
    regions = build_regions(label_map)

    assert list(regions) == [0, 1, 2]
    # region 0: (0,0), (1,0), (0,1) -> x in {0,1}, y in {0,1}
    assert regions[0].size == 3
    assert regions[0].bbox.as_tuple() == (0, 0, 2, 2)
    # region 1: whole right column, x = 2, y in {0,1,2}
    assert regions[1].size == 3
    assert regions[1].bbox.as_tuple() == (2, 0, 3, 3)
    # region 2: (1,1), (0,2), (1,2) -> x in {0,1}, y in {1,2}
    assert regions[2].size == 3
    assert regions[2].bbox.as_tuple() == (0, 1, 2, 3)
    # The boxes of 0 and 2 overlap; regions are not their boxes.
    assert regions[0].fill_ratio == 0.75


def test_case_e_single_pixel_region() -> None:
    """A lone pixel at x=2, y=1 inside a background region."""
    label_map = np.zeros((3, 4), dtype=np.int32)
    label_map[1, 2] = 1
    regions = build_regions(label_map)

    assert regions[1].size == 1
    assert regions[1].bbox.as_tuple() == (2, 1, 3, 2)
    assert regions[1].bbox.area == 1
    assert regions[0].size == 11


def test_case_f_non_contiguous_labels_are_supported_and_not_remapped() -> None:
    """2 2 7
    2 9 7
    """
    label_map = np.array([[2, 2, 7], [2, 9, 7]], dtype=np.int32)
    regions = build_regions(label_map)

    assert list(regions) == [2, 7, 9]  # ids are the label values, in increasing order
    assert all(regions[label].id == label for label in (2, 7, 9))
    assert regions[2].size == 3
    assert regions[2].bbox.as_tuple() == (0, 0, 2, 2)
    assert regions[7].size == 2
    assert regions[7].bbox.as_tuple() == (2, 0, 3, 2)
    assert regions[9].size == 1
    assert regions[9].bbox.as_tuple() == (1, 1, 2, 2)


def test_very_large_labels_take_the_compaction_path() -> None:
    """Labels far beyond H*W must not allocate an array of size max_label."""
    label_map = np.array([[10**10, 10**10], [5, 10**12]], dtype=np.int64)
    regions = build_regions(label_map)

    assert list(regions) == [5, 10**10, 10**12]
    assert regions[10**10].size == 2
    assert regions[10**10].bbox.as_tuple() == (0, 0, 2, 1)
    assert regions[5].bbox.as_tuple() == (0, 1, 1, 2)
    assert regions[10**12].bbox.as_tuple() == (1, 1, 2, 2)


def test_regions_partition_the_image() -> None:
    """On real Phase 1 output: sizes sum to H*W and boxes stay inside the image."""
    from segmentation.felzenszwalb import segment_image

    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, size=(32, 40, 3)).astype(np.uint8)
    label_map = segment_image(image, k=100.0, min_size=10).label_map
    regions = build_regions(label_map)

    height, width = label_map.shape
    assert sum(region.size for region in regions.values()) == height * width
    assert len(regions) == int(label_map.max()) + 1
    for region in regions.values():
        assert 0 <= region.bbox.x1 < region.bbox.x2 <= width
        assert 0 <= region.bbox.y1 < region.bbox.y2 <= height
        assert region.size <= region.bbox.area


def test_bounding_boxes_match_a_brute_force_reference() -> None:
    """Cross-check the vectorised extents against a naive per-region scan."""
    rng = np.random.default_rng(11)
    label_map = rng.integers(0, 6, size=(9, 7)).astype(np.int32)
    regions = build_regions(label_map)

    for label, region in regions.items():
        ys, xs = np.where(label_map == label)
        assert region.size == ys.size
        assert region.bbox.as_tuple() == (
            int(xs.min()),
            int(ys.min()),
            int(xs.max()) + 1,
            int(ys.max()) + 1,
        )


# ----------------------------------------------------------------------
# Case G: input validation
# ----------------------------------------------------------------------


def test_rejects_wrong_dimensionality() -> None:
    with pytest.raises(ValueError):
        build_regions(np.zeros((4,), dtype=np.int32))
    with pytest.raises(ValueError):
        build_regions(np.zeros((4, 4, 3), dtype=np.int32))


def test_rejects_non_integer_labels() -> None:
    with pytest.raises(TypeError):
        build_regions(np.zeros((4, 4), dtype=np.float32))


def test_rejects_negative_labels() -> None:
    label_map = np.array([[0, 1], [-1, 1]], dtype=np.int32)
    with pytest.raises(ValueError):
        build_regions(label_map)


def test_rejects_empty_label_map() -> None:
    with pytest.raises(ValueError):
        build_regions(np.zeros((0, 5), dtype=np.int32))
