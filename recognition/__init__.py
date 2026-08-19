"""Recognition-side descriptors (Phase 7+).

    proposal crop (h, w, 3)
      -> dense sampling grid                    K locations
      -> SIFT          (K, 128)   intensity
      -> OpponentSIFT  (K, 384)   O1, O2, O3
      -> RGB-SIFT      (K, 384)   R, G, B

These are the object-recognition descriptors of ICCV 2011 Section 4; they are
*not* the regional texture histogram used for grouping in Phase 3.

    descriptors (K, D)
      -> visual vocabulary (V, D)               k-means codebook   [Phase 8]
      -> word ids (K,)                          hard assignment
      -> bag-of-words (V,)                      L1-normalised

      -> spatial pyramid (C*V,)                 1x1+2x2+3x3+4x4    [Phase 9]
      -> 3 families concatenated (360,000,)     IJCV 2013 total

      -> HIK SVM, one per class                 decision_function  [Phase 10]

Hard-negative mining and retraining (Phase 11) are not implemented yet.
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
from recognition.bow import BOW_NORMALIZATIONS, bow_histogram, encode_bow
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

from recognition.fast_hik import FAST_HIK_MODES, AdditiveHIKClassifier
from recognition.hik_svm import (
    DEFAULT_C,
    HIKSVMModel,
    histogram_intersection,
    histogram_intersection_matrix,
    load_model,
    save_model,
    spatial_kernel_weights,
    train_hik_svm,
    train_one_vs_rest,
)
from recognition.spatial_pyramid import (
    DESCRIPTOR_FAMILY_ORDER,
    ICCV2011_PYRAMID,
    IJCV2013_PYRAMID,
    LAZEBNIK_PYRAMID,
    SpatialLevel,
    SpatialPyramid,
    assign_cells,
    concatenate_families,
    encode_spatial_bow,
    total_feature_dimension,
)
from recognition.vocabulary import (
    CLUSTERING_METHODS,
    ICCV2011_VOCABULARY_SIZE,
    IJCV2013_VOCABULARY_SIZE,
    VOCABULARY_SAMPLE_SIZE,
    VisualVocabulary,
    assign_words,
    build_vocabulary,
    load_vocabulary,
    sample_descriptors,
    save_vocabulary,
)

__all__ = [
    "BOW_NORMALIZATIONS",
    "AdditiveHIKClassifier",
    "DEFAULT_C",
    "FAST_HIK_MODES",
    "DESCRIPTOR_FAMILY_ORDER",
    "HIKSVMModel",
    "ICCV2011_PYRAMID",
    "IJCV2013_PYRAMID",
    "LAZEBNIK_PYRAMID",
    "SpatialLevel",
    "SpatialPyramid",
    "CLUSTERING_METHODS",
    "COLOR_SIFT_DIMENSION",
    "ICCV2011_VOCABULARY_SIZE",
    "IJCV2013_VOCABULARY_SIZE",
    "VOCABULARY_SAMPLE_SIZE",
    "VisualVocabulary",
    "assign_cells",
    "assign_words",
    "bow_histogram",
    "build_vocabulary",
    "concatenate_families",
    "encode_bow",
    "encode_spatial_bow",
    "histogram_intersection",
    "histogram_intersection_matrix",
    "load_model",
    "load_vocabulary",
    "sample_descriptors",
    "save_model",
    "save_vocabulary",
    "spatial_kernel_weights",
    "train_hik_svm",
    "train_one_vs_rest",
    "total_feature_dimension",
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
