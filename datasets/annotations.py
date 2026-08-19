"""PASCAL VOC annotation parsing -- the *only* place XML is read.

Reference
---------
PASCAL VOC 2007 development kit documentation, Section 2.3 ("Annotation") and
Section 2.4 ("difficult" objects): each image has an XML file listing objects
with a class ``<name>``, a ``<bndbox>`` and a ``<difficult>`` flag; "Objects
marked as 'difficult' [...] are currently ignored by the evaluation" (Section
4.4).

Coordinate conversion happens here and nowhere else
---------------------------------------------------
VOC bounding boxes are **1-based and inclusive**::

    <bndbox><xmin>1</xmin><ymin>1</ymin><xmax>1</xmax><ymax>1</ymax></bndbox>

is the single pixel at the image origin.  The internal convention of this
repository is **zero-based half-open** ``[x1, y1, x2, y2)`` (see
:mod:`detection.bbox`), in which that same pixel is ``[0, 0, 1, 1)``.  The
conversion is :func:`detection.bbox.from_voc`, applied once, right here, so no
downstream module ever has to know VOC's convention -- and an off-by-one cannot
leak into IoU, training-sample selection or evaluation.
"""

from __future__ import annotations

import xml.etree.ElementTree as ElementTree
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from datasets.splits import VOC_CLASSES, class_to_index
from detection.bbox import from_voc

__all__ = ["VOCAnnotation", "parse_voc_annotation", "annotation_path"]


@dataclass(frozen=True)
class VOCAnnotation:
    """Parsed annotation of one image, already in internal coordinates.

    Attributes
    ----------
    image_id : str
    boxes : numpy.ndarray
        Shape ``(N, 4)``, int32, ``[x1, y1, x2, y2)`` zero-based half-open.
    labels : numpy.ndarray
        Shape ``(N,)``, int32 -- indices into
        :data:`datasets.splits.VOC_CLASSES`.
    difficult : numpy.ndarray
        Shape ``(N,)``, bool -- VOC's ``difficult`` flag.
    width, height : int
        Image size from ``<size>``.
    filename : str
        Image file name from ``<filename>``.
    """

    image_id: str
    boxes: np.ndarray
    labels: np.ndarray
    difficult: np.ndarray
    width: int = 0
    height: int = 0
    filename: str = ""

    @property
    def num_objects(self) -> int:
        """``N``."""
        return int(self.boxes.shape[0])

    @property
    def class_names(self) -> tuple[str, ...]:
        """Per-object class name."""
        return tuple(VOC_CLASSES[int(index)] for index in self.labels.tolist())

    def without_difficult(self) -> "VOCAnnotation":
        """A copy holding only the non-difficult objects (the evaluated ones)."""
        keep = ~self.difficult
        return VOCAnnotation(
            image_id=self.image_id,
            boxes=self.boxes[keep],
            labels=self.labels[keep],
            difficult=self.difficult[keep],
            width=self.width,
            height=self.height,
            filename=self.filename,
        )

    def for_class(self, class_name: str) -> "VOCAnnotation":
        """A copy holding only the objects of one class."""
        keep = self.labels == class_to_index(class_name)
        return VOCAnnotation(
            image_id=self.image_id,
            boxes=self.boxes[keep],
            labels=self.labels[keep],
            difficult=self.difficult[keep],
            width=self.width,
            height=self.height,
            filename=self.filename,
        )


def annotation_path(voc_root: str | Path, image_id: str) -> Path:
    """Path of an image's annotation XML."""
    return Path(voc_root) / "Annotations" / f"{image_id}.xml"


def parse_voc_annotation(path: str | Path, image_id: str | None = None) -> VOCAnnotation:
    """Parse one VOC annotation XML into internal coordinates.

    Parameters
    ----------
    path : str or Path
        The ``Annotations/<id>.xml`` file.
    image_id : str or None
        Defaults to the file stem.

    Returns
    -------
    VOCAnnotation
        With boxes converted from VOC's 1-based inclusive form to the internal
        zero-based half-open form.

    Raises
    ------
    ValueError
        On an unknown class name or a malformed box -- both are data errors
        worth failing on rather than skipping silently.

    Notes
    -----
    IMPLEMENTATION NOTE:
        VOC coordinates are integers in the released annotations, but a few
        community re-releases store floats; values are read as floats and
        rounded, so such files parse instead of crashing.
    """
    xml_path = Path(path)
    tree = ElementTree.parse(xml_path)
    root = tree.getroot()

    size = root.find("size")
    width = int(float(size.findtext("width", "0"))) if size is not None else 0
    height = int(float(size.findtext("height", "0"))) if size is not None else 0

    voc_boxes: list[list[int]] = []
    labels: list[int] = []
    difficult: list[bool] = []
    for element in root.findall("object"):
        name = (element.findtext("name") or "").strip()
        labels.append(class_to_index(name))
        difficult.append(bool(int(element.findtext("difficult", "0") or 0)))
        box = element.find("bndbox")
        if box is None:
            raise ValueError(f"{xml_path}: object {name!r} has no <bndbox>")
        voc_boxes.append(
            [
                int(round(float(box.findtext("xmin", "0")))),
                int(round(float(box.findtext("ymin", "0")))),
                int(round(float(box.findtext("xmax", "0")))),
                int(round(float(box.findtext("ymax", "0")))),
            ]
        )

    if voc_boxes:
        boxes = from_voc(np.asarray(voc_boxes, dtype=np.int32))
    else:
        boxes = np.zeros((0, 4), dtype=np.int32)

    return VOCAnnotation(
        image_id=image_id or xml_path.stem,
        boxes=boxes,
        labels=np.asarray(labels, dtype=np.int32),
        difficult=np.asarray(difficult, dtype=bool),
        width=width,
        height=height,
        filename=root.findtext("filename", "") or "",
    )
