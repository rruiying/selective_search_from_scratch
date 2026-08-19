"""Tests for the VOC dataset layer: XML parsing, coordinates, splits, API.

The critical property is the coordinate conversion: VOC boxes are **1-based and
inclusive**, the repository's are **zero-based and half-open**, and an off-by-one
here would silently shift every IoU, training sample and AP in the project.
"""

from __future__ import annotations

import numpy as np
import pytest

from datasets.annotations import VOCAnnotation, parse_voc_annotation
from datasets.splits import VOC_CLASSES, VOC_SPLITS, class_to_index, read_split
from datasets.transforms import clip_boxes_to_image, crop_image
from datasets.voc import VOCDataset
from detection.bbox import to_voc
from scripts.make_synthetic_voc import make_synthetic_voc

ANNOTATION_XML = """<annotation>
  <folder>VOC2007</folder>
  <filename>000001.jpg</filename>
  <size><width>353</width><height>500</height><depth>3</depth></size>
  <object>
    <name>dog</name>
    <difficult>0</difficult>
    <bndbox><xmin>48</xmin><ymin>240</ymin><xmax>195</xmax><ymax>371</ymax></bndbox>
  </object>
  <object>
    <name>person</name>
    <difficult>1</difficult>
    <bndbox><xmin>8</xmin><ymin>12</ymin><xmax>352</xmax><ymax>498</ymax></bndbox>
  </object>
</annotation>
"""

ONE_PIXEL_XML = """<annotation>
  <filename>x.jpg</filename>
  <size><width>10</width><height>10</height><depth>3</depth></size>
  <object>
    <name>cat</name>
    <difficult>0</difficult>
    <bndbox><xmin>1</xmin><ymin>1</ymin><xmax>1</xmax><ymax>1</ymax></bndbox>
  </object>
</annotation>
"""


# ----------------------------------------------------------------------
# Classes and splits
# ----------------------------------------------------------------------


def test_twenty_voc_classes_declared_once() -> None:
    assert len(VOC_CLASSES) == 20
    assert len(set(VOC_CLASSES)) == 20
    assert VOC_CLASSES[0] == "aeroplane" and VOC_CLASSES[-1] == "tvmonitor"
    assert class_to_index("person") == VOC_CLASSES.index("person")
    with pytest.raises(ValueError):
        class_to_index("unicorn")


def test_official_splits() -> None:
    assert VOC_SPLITS == ("train", "val", "trainval", "test")


def test_read_split_reads_the_official_file(tmp_path) -> None:
    root = tmp_path / "VOC2007"
    (root / "ImageSets" / "Main").mkdir(parents=True)
    (root / "ImageSets" / "Main" / "trainval.txt").write_text("000001\n000002\n000003\n")
    assert read_split(root, "trainval") == ["000001", "000002", "000003"]


def test_read_split_tolerates_the_per_class_label_column(tmp_path) -> None:
    """VOC's <class>_<split>.txt files carry a 1/-1 column; ids still parse."""
    root = tmp_path / "VOC2007"
    (root / "ImageSets" / "Main").mkdir(parents=True)
    (root / "ImageSets" / "Main" / "train.txt").write_text("000001  1\n000002 -1\n")
    assert read_split(root, "train") == ["000001", "000002"]


def test_missing_split_file_names_the_path(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="download_voc"):
        read_split(tmp_path, "test")


# ----------------------------------------------------------------------
# Annotation parsing and the coordinate convention
# ----------------------------------------------------------------------


def test_parse_annotation_converts_voc_to_internal_coordinates(tmp_path) -> None:
    """VOC [48, 240, 195, 371] (1-based inclusive) -> [47, 239, 195, 371)."""
    path = tmp_path / "000001.xml"
    path.write_text(ANNOTATION_XML)

    annotation = parse_voc_annotation(path)

    assert annotation.image_id == "000001"
    assert annotation.num_objects == 2
    assert annotation.boxes[0].tolist() == [47, 239, 195, 371]
    assert annotation.class_names == ("dog", "person")
    assert annotation.difficult.tolist() == [False, True]
    assert annotation.width == 353 and annotation.height == 500
    # Width in the internal convention is x2 - x1, with no +1.
    assert annotation.boxes[0][2] - annotation.boxes[0][0] == 195 - 48 + 1


def test_one_pixel_box_round_trips(tmp_path) -> None:
    """VOC [1,1,1,1] is one pixel; internally that is [0,0,1,1)."""
    path = tmp_path / "x.xml"
    path.write_text(ONE_PIXEL_XML)

    annotation = parse_voc_annotation(path)
    assert annotation.boxes[0].tolist() == [0, 0, 1, 1]
    assert (annotation.boxes[0][2] - annotation.boxes[0][0]) == 1
    assert to_voc(annotation.boxes)[0].tolist() == [1, 1, 1, 1]


def test_annotation_filters() -> None:
    annotation = VOCAnnotation(
        image_id="i",
        boxes=np.array([[0, 0, 5, 5], [5, 5, 9, 9], [1, 1, 3, 3]], dtype=np.int32),
        labels=np.array([class_to_index("dog"), class_to_index("cat"), class_to_index("dog")],
                        dtype=np.int32),
        difficult=np.array([False, False, True]),
    )
    assert annotation.without_difficult().num_objects == 2
    assert annotation.for_class("dog").num_objects == 2
    assert annotation.for_class("dog").without_difficult().num_objects == 1
    assert annotation.for_class("cat").boxes.tolist() == [[5, 5, 9, 9]]


def test_unknown_class_is_rejected(tmp_path) -> None:
    path = tmp_path / "bad.xml"
    path.write_text(ANNOTATION_XML.replace("<name>dog</name>", "<name>dragon</name>"))
    with pytest.raises(ValueError, match="unknown VOC class"):
        parse_voc_annotation(path)


def test_annotation_without_objects(tmp_path) -> None:
    path = tmp_path / "empty.xml"
    path.write_text("<annotation><size><width>4</width><height>4</height></size></annotation>")
    annotation = parse_voc_annotation(path)
    assert annotation.num_objects == 0
    assert annotation.boxes.shape == (0, 4)


# ----------------------------------------------------------------------
# Dataset API
# ----------------------------------------------------------------------


def test_dataset_sample_shape_contract(tmp_path) -> None:
    root = make_synthetic_voc(tmp_path / "VOC2007", num_images=4, seed=1)
    dataset = VOCDataset(root, "trainval")

    assert len(dataset) == 4
    sample = dataset[0]
    assert set(sample) == {"image", "image_id", "boxes", "labels", "class_names", "difficult"}
    assert sample["image"].ndim == 3 and sample["image"].shape[2] == 3
    assert sample["image"].dtype == np.uint8
    assert sample["boxes"].shape[1] == 4
    assert sample["boxes"].shape[0] == sample["labels"].shape[0] == sample["difficult"].shape[0]
    assert "VOC2007" in dataset.describe()


def test_dataset_annotation_access_does_not_need_pixels(tmp_path) -> None:
    root = make_synthetic_voc(tmp_path / "VOC2007", num_images=3, seed=2)
    dataset = VOCDataset(root, "trainval")
    annotation = dataset.annotation(0)
    assert annotation.num_objects >= 1
    assert dataset.annotation(dataset.image_ids[0]).image_id == dataset.image_ids[0]


def test_dataset_iteration_and_explicit_ids(tmp_path) -> None:
    root = make_synthetic_voc(tmp_path / "VOC2007", num_images=4, seed=3)
    subset = VOCDataset(root, "trainval", image_ids=["000000", "000002"])
    assert len(subset) == 2
    assert [sample["image_id"] for sample in subset] == ["000000", "000002"]


def test_dataset_boxes_lie_inside_the_image(tmp_path) -> None:
    root = make_synthetic_voc(tmp_path / "VOC2007", num_images=5, seed=4)
    dataset = VOCDataset(root, "trainval")
    for sample in dataset:
        height, width = sample["image"].shape[:2]
        boxes = sample["boxes"]
        assert np.all(boxes[:, 0] >= 0) and np.all(boxes[:, 1] >= 0)
        assert np.all(boxes[:, 2] <= width) and np.all(boxes[:, 3] <= height)
        assert np.all(boxes[:, 2] > boxes[:, 0]) and np.all(boxes[:, 3] > boxes[:, 1])


def test_dataset_rejects_a_non_voc_directory(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        VOCDataset(tmp_path, "trainval", image_ids=["x"])


# ----------------------------------------------------------------------
# Transforms
# ----------------------------------------------------------------------


def test_crop_is_a_plain_slice() -> None:
    image = np.arange(100, dtype=np.uint8).reshape(10, 10)
    crop = crop_image(image, np.array([2, 3, 5, 7]))
    assert crop.shape == (4, 3)
    assert np.array_equal(crop, image[3:7, 2:5])
    with pytest.raises(ValueError):
        crop_image(image, np.array([2, 3, 2, 7]))


def test_clip_boxes_keeps_them_non_empty() -> None:
    boxes = np.array([[0, 0, 20, 20], [5, 5, 8, 9]], dtype=np.int32)
    clipped = clip_boxes_to_image(boxes, height=10, width=12)
    assert clipped[0].tolist() == [0, 0, 12, 10]
    assert clipped[1].tolist() == [5, 5, 8, 9]
    assert np.all(clipped[:, 2] > clipped[:, 0]) and np.all(clipped[:, 3] > clipped[:, 1])
