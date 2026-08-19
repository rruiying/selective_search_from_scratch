"""Visualisation helpers for label maps produced by Phase 1.

These functions are presentation-only: they never change a segmentation, they
only turn the ``(H, W)`` int32 label map into something a human can look at.

Shape notes
-----------
    label_map (H, W) int32   -> colour_image (H, W, 3) uint8
    image (H, W, 3) uint8 + label_map (H, W) -> overlay (H, W, 3) uint8
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

__all__ = [
    "random_label_colors",
    "label_map_to_color_image",
    "draw_segmentation_boundaries",
    "save_image",
]


def random_label_colors(num_labels: int, seed: int = 0) -> np.ndarray:
    """Return one random RGB colour per label.

    Parameters
    ----------
    num_labels : int
        Number of distinct labels ``R``.
    seed : int
        Seed of the ``numpy.random.Generator``, so figures are reproducible.

    Returns
    -------
    numpy.ndarray
        Shape ``(R, 3)``, dtype uint8.
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(num_labels, 3), dtype=np.uint8)


def label_map_to_color_image(label_map: np.ndarray, seed: int = 0) -> np.ndarray:
    """Colour every region with a random colour (the paper's Figure 2 style).

    Parameters
    ----------
    label_map : numpy.ndarray
        Shape ``(H, W)``, integer labels in ``0 .. R-1``.
    seed : int
        Colour seed.

    Returns
    -------
    numpy.ndarray
        Shape ``(H, W, 3)``, dtype uint8.
    """
    labels = np.asarray(label_map)
    if labels.ndim != 2:
        raise ValueError(f"label_map must have shape (H, W), got {labels.shape}")
    num_labels = int(labels.max()) + 1 if labels.size else 0
    colors = random_label_colors(num_labels, seed=seed)
    return colors[labels]


def draw_segmentation_boundaries(
    image: np.ndarray,
    label_map: np.ndarray,
    color: tuple[int, int, int] = (255, 0, 0),
) -> np.ndarray:
    """Draw region boundaries on a *copy* of the original image.

    A pixel is marked when its label differs from the label of its right or
    bottom neighbour.

    Parameters
    ----------
    image : numpy.ndarray
        Shape ``(H, W)`` or ``(H, W, 3)``; uint8 or float on the ``[0, 255]``
        scale.
    label_map : numpy.ndarray
        Shape ``(H, W)``.
    color : tuple of int
        RGB colour of the boundary pixels.

    Returns
    -------
    numpy.ndarray
        Shape ``(H, W, 3)``, dtype uint8.  The input image is never modified.
    """
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    canvas = np.clip(array, 0, 255).astype(np.uint8).copy()

    labels = np.asarray(label_map)
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    boundary[:-1, :] |= labels[:-1, :] != labels[1:, :]
    canvas[boundary] = np.asarray(color, dtype=np.uint8)
    return canvas


def save_image(array: np.ndarray, path: str | Path) -> Path:
    """Save an ``(H, W, 3)`` uint8 array as an image file, creating parent dirs.

    Returns
    -------
    pathlib.Path
        The path that was written.
    """
    from PIL import Image  # imported lazily so core algorithms stay Pillow-free

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(array, dtype=np.uint8)).save(destination)
    return destination
