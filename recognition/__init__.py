"""Recognition-side descriptors (Phase 7+).

    proposal crop (h, w, 3)
      -> dense sampling grid                    K locations
      -> SIFT          (K, 128)   intensity
      -> OpponentSIFT  (K, 384)   O1, O2, O3
      -> RGB-SIFT      (K, 384)   R, G, B

These are the object-recognition descriptors of ICCV 2011 Section 4; they are
*not* the regional texture histogram used for grouping in Phase 3.

Phases 8-10 (visual vocabulary, bag-of-words, spatial pyramid, HIK SVM) are not
implemented yet.
"""

from __future__ import annotations

from recognition.color_sift import (
    COLOR_SIFT_DIMENSION,
    DESCRIPTOR_TYPES,
    OPPONENT_MATRIX,
    extract_descriptors,
    extract_opponent_sift,
    extract_proposal_descriptors,
    extract_rgb_sift,
    to_absolute_positions,
    to_intensity,
    to_opponent,
)
from recognition.dense_sift import (
    SIFT_CLIP_VALUE,
    SIFT_DESCRIPTOR_DIMENSION,
    SIFT_ORIENTATION_BINS,
    SIFT_SPATIAL_CELLS,
    SIFT_SUPPORT_SIZE,
    DenseDescriptorSet,
    dense_sampling_grid,
    extract_dense_sift,
    image_gradients,
    normalize_sift_descriptors,
)

__all__ = [
    "COLOR_SIFT_DIMENSION",
    "DESCRIPTOR_TYPES",
    "DenseDescriptorSet",
    "OPPONENT_MATRIX",
    "SIFT_CLIP_VALUE",
    "SIFT_DESCRIPTOR_DIMENSION",
    "SIFT_ORIENTATION_BINS",
    "SIFT_SPATIAL_CELLS",
    "SIFT_SUPPORT_SIZE",
    "dense_sampling_grid",
    "extract_dense_sift",
    "extract_descriptors",
    "extract_opponent_sift",
    "extract_proposal_descriptors",
    "extract_rgb_sift",
    "image_gradients",
    "normalize_sift_descriptors",
    "to_absolute_positions",
    "to_intensity",
    "to_opponent",
]
