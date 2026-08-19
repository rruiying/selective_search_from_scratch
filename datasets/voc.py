"""The PASCAL VOC dataset API.

One sample looks like::

    {
        "image":       (H, W, 3) uint8 RGB
        "image_id":    str
        "boxes":       (N, 4) int32, internal [x1, y1, x2, y2)
        "labels":      (N,)   int32, indices into VOC_CLASSES
        "class_names": tuple[str, ...]
        "difficult":   (N,)   bool
    }

Design notes
------------
* **NumPy and Pillow only** -- no PyTorch.  This is a classical-CV repository and
  a dataset here is a list of ids plus two directories.
* **Lazy image loading**: ``dataset[i]`` decodes one JPEG; ``dataset.annotation(i)``
  reads only the XML, which is what proposal-recall and evaluation runs need.
  Nothing preloads the 9,963 images.
* XML parsing lives in :mod:`datasets.annotations`; splits and the class list in
  :mod:`datasets.splits`.  This module only joins them to the file system.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

from datasets.annotations import VOCAnnotation, annotation_path, parse_voc_annotation
from datasets.splits import VOC_CLASSES, read_split

__all__ = ["VOCDataset", "load_image"]


def load_image(path: str | Path) -> np.ndarray:
    """Load an image as ``(H, W, 3)`` uint8 RGB."""
    from PIL import Image

    with Image.open(path) as handle:
        return np.asarray(handle.convert("RGB"), dtype=np.uint8)


class VOCDataset:
    """Lazy access to one VOC split.

    Parameters
    ----------
    root : str or Path
        A ``VOC2007`` directory containing ``Annotations``, ``JPEGImages`` and
        ``ImageSets``.
    split : str
        One of :data:`datasets.splits.VOC_SPLITS`.
    image_ids : sequence of str or None
        Optional explicit id list, overriding the split file -- used by the smoke
        pipeline to run on a handful of images.

    Attributes
    ----------
    class_names : tuple[str, ...]
        :data:`datasets.splits.VOC_CLASSES`, exposed so callers need not import
        it separately.
    """

    def __init__(
        self,
        root: str | Path,
        split: str = "trainval",
        image_ids: list[str] | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.class_names = VOC_CLASSES
        self.image_ids = list(image_ids) if image_ids is not None else read_split(self.root, split)
        if not (self.root / "JPEGImages").exists():
            raise FileNotFoundError(
                f"{self.root / 'JPEGImages'} not found; is {self.root} a VOC2007 directory?"
            )

    def __len__(self) -> int:
        return len(self.image_ids)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        for index in range(len(self)):
            yield self[index]

    def image_path(self, index_or_id: int | str) -> Path:
        """Path of the JPEG for an index or an image id."""
        image_id = self._resolve(index_or_id)
        return self.root / "JPEGImages" / f"{image_id}.jpg"

    def annotation(self, index_or_id: int | str) -> VOCAnnotation:
        """Parsed annotation, without decoding the image.

        This is the cheap accessor: proposal recall and detection evaluation
        never need pixels.
        """
        image_id = self._resolve(index_or_id)
        return parse_voc_annotation(annotation_path(self.root, image_id), image_id)

    def image(self, index_or_id: int | str) -> np.ndarray:
        """Decode one image as ``(H, W, 3)`` uint8 RGB."""
        return load_image(self.image_path(index_or_id))

    def __getitem__(self, index: int) -> dict[str, Any]:
        """Return the full sample dict (see the module docstring)."""
        image_id = self.image_ids[index]
        annotation = self.annotation(image_id)
        return {
            "image": self.image(image_id),
            "image_id": image_id,
            "boxes": annotation.boxes,
            "labels": annotation.labels,
            "class_names": annotation.class_names,
            "difficult": annotation.difficult,
        }

    def _resolve(self, index_or_id: int | str) -> str:
        if isinstance(index_or_id, str):
            return index_or_id
        return self.image_ids[index_or_id]

    def describe(self) -> str:
        """One-line summary."""
        return f"VOC {self.root.name} [{self.split}]: {len(self)} images, {len(VOC_CLASSES)} classes"
