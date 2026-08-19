"""Image/box transforms shared by the dataset layer.

Kept intentionally small: the historical pipeline does **no** resizing, no data
augmentation and no normalisation of the image itself -- Selective Search runs on
the image as it is, and descriptors are computed on the raw crop.  What is needed
is only the conversion between the internal box convention and VOC's, which lives
in :mod:`detection.bbox`, plus the crop helper below.
"""

from __future__ import annotations

import numpy as np

from detection.bbox import validate_boxes

__all__ = ["crop_image", "clip_boxes_to_image"]


def crop_image(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Crop ``image`` to an internal ``[x1, y1, x2, y2)`` box.

    No coordinate conversion is needed: half-open boxes are exactly NumPy slices,
    which is the practical payoff of using one convention throughout.
    """
    x1, y1, x2, y2 = (int(value) for value in np.asarray(box).reshape(-1))
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f"box [{x1}, {y1}, {x2}, {y2}) is empty or inverted")
    return np.asarray(image)[y1:y2, x1:x2]


def clip_boxes_to_image(boxes: np.ndarray, height: int, width: int) -> np.ndarray:
    """Clip boxes to the image rectangle, keeping them non-empty.

    VOC annotations occasionally exceed the stated image size by a pixel; clipping
    keeps every downstream area/IoU computation well defined.
    """
    array = validate_boxes(boxes).copy()
    if array.shape[0] == 0:
        return array
    array[:, 0] = np.clip(array[:, 0], 0, max(width - 1, 0))
    array[:, 1] = np.clip(array[:, 1], 0, max(height - 1, 0))
    array[:, 2] = np.clip(array[:, 2], array[:, 0] + 1, width)
    array[:, 3] = np.clip(array[:, 3], array[:, 1] + 1, height)
    return array
