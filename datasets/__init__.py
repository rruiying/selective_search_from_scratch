"""PASCAL VOC dataset layer: splits, annotation parsing, and the dataset API."""

from __future__ import annotations

from datasets.annotations import VOCAnnotation, annotation_path, parse_voc_annotation
from datasets.splits import VOC_CLASSES, VOC_SPLITS, class_to_index, read_split
from datasets.transforms import clip_boxes_to_image, crop_image
from datasets.voc import VOCDataset, load_image

__all__ = [
    "VOCAnnotation",
    "VOCDataset",
    "VOC_CLASSES",
    "VOC_SPLITS",
    "annotation_path",
    "class_to_index",
    "clip_boxes_to_image",
    "crop_image",
    "load_image",
    "parse_voc_annotation",
    "read_split",
]
