"""Phase 8: bag-of-visual-words histograms.

The fixed-length transition
---------------------------
::

    descriptors (K, D)  ->  word ids (K,)  ->  histogram (V,)

``K`` disappears here: however many descriptors a proposal produced, the result
is one ``V``-dimensional vector.  That is the whole point of the bag-of-words
step, and it is what lets a linear/kernel classifier see proposals of any size.

Source
------
K. E. A. van de Sande, T. Gevers, C. G. M. Snoek, "Evaluating Color Descriptors
for Object and Scene Recognition", TPAMI 32(9):1582-1596, 2010, Section IV -- the
software used by van de Sande et al., ICCV 2011, Section 4 ("Software from [26]
is used"):

    "The bag-of-words model performs vector quantization of the color descriptors
     in an image against a visual codebook.  A descriptor is assigned to the
     codebook element which is closest in Euclidian space.  **To be independent
     of the total number of descriptors in an image, the feature vector is
     normalized to sum to 1.**"

So the histogram is **L1-normalised** -- counts divided by their total.  That is
a sourced fact, not a default: raw counts would grow with the crop area, and a
large proposal would dominate a small one purely through size.

The released Selective Search code counts words the same way.
``Dependencies/mexCountWordsIndex.cpp`` accumulates
``histogram[word][region]++`` and returns the per-region totals alongside, which
is exactly what an L1 normalisation needs; its companion
``Dependencies/NormalizeRows.m`` documents the convention for the degenerate row:
"All rows sum to one except the ones that are zero in the first place: these
remain zero."  This module does the same -- an empty proposal yields an all-zero
histogram, never a NaN.

IMPLEMENTATION NOTE (no L2 option):
    Only ``"l1"`` (the paper's rule) and ``"none"`` (raw counts, what the
    reference mex file returns before normalisation) are offered.  An L2 variant
    is common in later bag-of-words literature but is not what this pipeline
    used, so it is deliberately absent rather than exposed as a tempting knob.

IMPLEMENTATION NOTE (no spatial subdivision here):
    This is the *global* histogram over a whole descriptor set.  The 1x1 / 2x2 /
    3x3 / 4x4 spatial pyramid of ICCV 2011 and IJCV 2013 is Phase 9; it will
    reuse the ``positions`` array that Phase 7 keeps alongside the descriptors,
    and call into this module once per spatial cell.
"""

from __future__ import annotations

import numpy as np

from recognition.vocabulary import DEFAULT_CHUNK_SIZE, VisualVocabulary, assign_words

__all__ = ["BOW_NORMALIZATIONS", "bow_histogram", "encode_bow"]

#: Supported normalisations; ``"l1"`` is the paper's, ``"none"`` the raw counts.
BOW_NORMALIZATIONS: tuple[str, ...] = ("l1", "none")


def bow_histogram(
    word_ids: np.ndarray,
    vocabulary_size: int,
    *,
    normalize: str = "l1",
) -> np.ndarray:
    """Histogram visual-word ids into a fixed-length bag-of-words vector.

    Reference
    ---------
    TPAMI 2010, Section IV: "the feature vector is normalized to sum to 1".

    Mathematical definition
    -----------------------
    ::

        n_j = #{ i : word_i == j }          j = 0 .. V-1
        h   = n / sum(n)                    for normalize="l1"

    Parameters
    ----------
    word_ids : numpy.ndarray
        Shape ``(K,)``, integer, values in ``[0, vocabulary_size)``.  ``K = 0`` is
        valid and yields an all-zero histogram.
    vocabulary_size : int
        ``V``.  Fixed by the codebook, not by the data, so words that never occur
        still get their (zero) bin.
    normalize : str
        ``"l1"`` (default, the paper's rule) or ``"none"`` for raw counts.

    Returns
    -------
    numpy.ndarray
        Shape ``(V,)``, dtype float32.  With ``"l1"`` it sums to 1, except for an
        empty input which stays all zeros (matching the reference's
        ``NormalizeRows.m``: rows that are zero to begin with "remain zero").

    Complexity
    ----------
    ``O(K + V)`` -- one ``bincount``.  Note this is the *cheap* half: the
    expensive part is the ``O(K * V * D)`` nearest-centre assignment that
    produced ``word_ids``, and bag-of-words does not remove that cost.
    """
    if normalize not in BOW_NORMALIZATIONS:
        raise ValueError(
            f"normalize must be one of {BOW_NORMALIZATIONS}, got {normalize!r}"
        )
    if vocabulary_size <= 0:
        raise ValueError(f"vocabulary_size must be positive, got {vocabulary_size}")

    ids = np.asarray(word_ids)
    if ids.ndim != 1:
        raise ValueError(f"word_ids must be 1-D, got shape {ids.shape}")
    if ids.size and not np.issubdtype(ids.dtype, np.integer):
        raise TypeError(f"word_ids must have an integer dtype, got {ids.dtype}")
    if ids.size:
        if int(ids.min()) < 0 or int(ids.max()) >= vocabulary_size:
            raise ValueError(
                f"word ids must lie in [0, {vocabulary_size}), got "
                f"[{int(ids.min())}, {int(ids.max())}]"
            )

    counts = np.bincount(ids.astype(np.int64), minlength=vocabulary_size).astype(np.float64)
    if normalize == "l1":
        total = counts.sum()
        if total > 0:
            counts = counts / total
    return counts.astype(np.float32)


def encode_bow(
    descriptors: np.ndarray,
    vocabulary: VisualVocabulary,
    *,
    normalize: str = "l1",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> np.ndarray:
    """Encode a descriptor set as one bag-of-words vector.

    Runs the two steps of TPAMI 2010's bag-of-words model back to back: hard
    assignment to the Euclidean-nearest codebook element, then the normalised
    histogram.

    Parameters
    ----------
    descriptors : numpy.ndarray
        Shape ``(K, D)`` from Phase 7.  ``D`` must match the vocabulary;
        ``K = 0`` is valid.
    vocabulary : VisualVocabulary
        Codebook for this descriptor type.
    normalize : str
        See :func:`bow_histogram`.
    chunk_size : int
        Rows per assignment chunk; does not change the result.

    Returns
    -------
    numpy.ndarray
        Shape ``(V,)``, dtype float32 -- the fixed-length representation of a
        variable-length descriptor set.

    Shape notes
    -----------
    ``(K, 128) -> (4096,)`` for SIFT, ``(K, 384) -> (4096,)`` for the colour
    variants: the output length depends only on the codebook.

    Complexity
    ----------
    ``O(K * V * D)`` for the assignment plus ``O(K + V)`` for the histogram.
    """
    word_ids = assign_words(descriptors, vocabulary, chunk_size=chunk_size)
    return bow_histogram(word_ids, vocabulary.size, normalize=normalize)
