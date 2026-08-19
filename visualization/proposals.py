"""Drawing object proposals onto an image.

IMPORTANT -- what this is and is not
------------------------------------
There is **no decoder and no spatial reconstruction** anywhere in this pipeline.
The image shown is the original ``(H, W, 3)`` array; proposals are rectangles
drawn onto a *copy* of it.  Selective Search never transforms the image into
another space and back -- it only ever produces coordinates.

Shape notes
-----------
    image  (H, W, 3) uint8   +   boxes (M, 4) int32   ->   canvas (H, W, 3) uint8
"""

from __future__ import annotations

import numpy as np

from detection.bbox import validate_boxes

__all__ = ["draw_boxes"]


def draw_boxes(
    image: np.ndarray,
    boxes: np.ndarray,
    *,
    color: tuple[int, int, int] = (255, 0, 0),
    thickness: int = 1,
) -> np.ndarray:
    """Draw box outlines on a copy of ``image``.

    Parameters
    ----------
    image : numpy.ndarray
        Shape ``(H, W)`` or ``(H, W, 3)``; uint8 or float on the ``[0, 255]``
        scale.  Never modified.
    boxes : numpy.ndarray
        Shape ``(M, 4)`` in the internal ``[x1, y1, x2, y2)`` convention, so the
        drawn rectangle spans columns ``x1 .. x2-1`` inclusive.
    color : tuple of int
        RGB outline colour.
    thickness : int
        Outline thickness in pixels.

    Returns
    -------
    numpy.ndarray
        Shape ``(H, W, 3)``, dtype uint8.

    Complexity
    ----------
    ``O(M * (width + height) * thickness)``; boxes are clipped to the image.
    """
    if thickness < 1:
        raise ValueError(f"thickness must be >= 1, got {thickness}")
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    canvas = np.clip(array, 0, 255).astype(np.uint8).copy()
    height, width = canvas.shape[:2]
    outline = np.asarray(color, dtype=np.uint8)

    for x1, y1, x2, y2 in validate_boxes(boxes).tolist():
        # Clip to the image, keeping the half-open convention.
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width, x2), min(height, y2)
        if x2 <= x1 or y2 <= y1:
            continue
        top = slice(y1, min(y1 + thickness, y2))
        bottom = slice(max(y2 - thickness, y1), y2)
        left = slice(x1, min(x1 + thickness, x2))
        right = slice(max(x2 - thickness, x1), x2)
        canvas[top, x1:x2] = outline
        canvas[bottom, x1:x2] = outline
        canvas[y1:y2, left] = outline
        canvas[y1:y2, right] = outline
    return canvas
