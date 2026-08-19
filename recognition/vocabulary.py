"""Phase 8: the visual vocabulary (codebook) and hard visual-word assignment.

Where this sits
---------------
This is where a *variable* number of local descriptors first becomes a
*fixed-length* vector::

    proposal crop     (h_i, w_i, 3)
      -> descriptors  (K_i, D)      K_i varies with the crop      [Phase 7]
      -> vocabulary   (V, D)        learned once, offline         [Phase 8, here]
      -> word ids     (K_i,)        hard nearest-centre assignment
      -> BoW          (V,)          fixed length, K_i has vanished [recognition.bow]

Sources
-------
The Selective Search papers state the codebook size and defer the rest to the
software of van de Sande et al.:

* van de Sande et al., ICCV 2011, Section 4: "Software from [26] is used.  We use
  a visual codebook of size 4,096 and a spatial pyramid with 4 levels."
* Uijlings et al., IJCV 2013, Section 4: "We use a visual codebook of size 4,000
  and a spatial pyramid with 4 levels using a 1x1, 2x2, 3x3. and 4x4 division.
  This gives a total feature vector length of 360,000."

and that software's protocol is documented in reference [26] / [32]:

* K. E. A. van de Sande, T. Gevers, C. G. M. Snoek, "Evaluating Color Descriptors
  for Object and Scene Recognition", TPAMI 32(9):1582-1596, 2010, Section IV:

      "The bag-of-words model performs vector quantization of the color
       descriptors in an image against a visual codebook.  A descriptor is
       assigned to the codebook element which is closest in Euclidian space.  To
       be independent of the total number of descriptors in an image, the feature
       vector is normalized to sum to 1.

       The visual codebook is constructed by applying k-means clustering to
       200,000 randomly sampled descriptors from the set of images available for
       training.  In this paper, visual codebooks with 4,000 elements are used."

That single paragraph settles four of the questions this phase has to answer:
**k-means**, **200,000 randomly sampled training descriptors**, **hard assignment
to the Euclidean-nearest centre**, and **L1 normalisation** of the histogram (the
last one lives in :mod:`recognition.bow`).

Sanity check on the sizes: IJCV 2013's stated total feature length is
``360,000 = 3 descriptor types x 4,000 words x 30 spatial cells`` (1+4+9+16), so
each descriptor type contributes its own 4,000-word histogram.

One vocabulary per descriptor type
----------------------------------
SIFT is 128-d while OpponentSIFT and RGB-SIFT are 384-d, so a shared codebook is
impossible for those; and the two 384-d descriptors live in different feature
spaces (opponent channels vs raw RGB channels), so they get separate codebooks
too -- the pipeline above is run once per descriptor type.  Every vocabulary
records its ``descriptor_type`` and refuses descriptors of the wrong width.

IMPLEMENTATION NOTE (what is delegated to scikit-learn):
    Only the k-means optimisation itself -- ``sklearn.cluster.KMeans`` (Lloyd's
    algorithm with k-means++ initialisation) or ``MiniBatchKMeans``.  k-means is
    not a Selective Search algorithm and is not what this repository exists to
    re-derive; everything specific to the method -- the sampling protocol, the
    assignment rule, the histogram and its normalisation -- is implemented here.
    ``random_state`` and ``n_init`` are always passed explicitly so results never
    depend on a scikit-learn version default.

IMPLEMENTATION NOTE (unspecified k-means details):
    Neither paper states the initialisation, the number of restarts, the
    convergence tolerance, or whether the exact or mini-batch variant was used.
    The defaults here are exact k-means with k-means++ and ``n_init = 3``;
    ``method="minibatch_kmeans"`` is available because the paper's own protocol
    (200,000 descriptors, 4,000 clusters) is expensive for exact Lloyd iterations.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

__all__ = [
    "ICCV2011_VOCABULARY_SIZE",
    "IJCV2013_VOCABULARY_SIZE",
    "VOCABULARY_SAMPLE_SIZE",
    "CLUSTERING_METHODS",
    "VisualVocabulary",
    "sample_descriptors",
    "build_vocabulary",
    "assign_words",
    "save_vocabulary",
    "load_vocabulary",
    "iter_descriptor_files",
]

#: ICCV 2011, Section 4: "a visual codebook of size 4,096".
ICCV2011_VOCABULARY_SIZE = 4096

#: IJCV 2013, Section 4 (and TPAMI 2010): "visual codebooks with 4,000 elements".
IJCV2013_VOCABULARY_SIZE = 4000

#: TPAMI 2010, Section IV: k-means over "200,000 randomly sampled descriptors".
VOCABULARY_SAMPLE_SIZE = 200_000

#: Clustering back-ends; see the module docstring for what is delegated.
CLUSTERING_METHODS: tuple[str, ...] = ("kmeans", "minibatch_kmeans")

#: Rows processed per chunk during assignment (memory/speed trade-off only).
DEFAULT_CHUNK_SIZE = 4096


@dataclass(frozen=True)
class VisualVocabulary:
    """A learned codebook of visual words for one descriptor type.

    Attributes
    ----------
    centers : numpy.ndarray
        Shape ``(V, D)``, float32 -- the k-means cluster centres, i.e. the visual
        words.  Row ``j`` is word ``j``.
    descriptor_type : str
        Which Phase 7 descriptor this codebook was trained on (``"sift"``,
        ``"opponentsift"``, ``"rgbsift"``).  Used to catch mismatches early.
    metric : str
        Always ``"euclidean"``: TPAMI 2010 assigns "to the codebook element which
        is closest in Euclidian space".  Stored so a checkpoint is
        self-describing.
    seed : int or None
        Random seed used for sampling and clustering, for reproducibility.
    metadata : dict[str, str]
        Free-form provenance (clustering method, number of training descriptors,
        ...).  Values are strings so the checkpoint stays a plain ``.npz``.
    """

    centers: np.ndarray
    descriptor_type: str
    metric: str = "euclidean"
    seed: int | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        centers = np.asarray(self.centers)
        if centers.ndim != 2:
            raise ValueError(f"centers must be (V, D), got shape {centers.shape}")
        if centers.shape[0] == 0 or centers.shape[1] == 0:
            raise ValueError(f"centers must be non-empty, got shape {centers.shape}")
        if not np.all(np.isfinite(centers)):
            raise ValueError("centers contain non-finite values (NaN or Inf)")
        if self.metric != "euclidean":
            raise ValueError(
                f"metric must be 'euclidean' (TPAMI 2010 assigns to the closest "
                f"codebook element in Euclidean space), got {self.metric!r}"
            )
        object.__setattr__(self, "centers", centers.astype(np.float32, copy=False))

    @property
    def size(self) -> int:
        """``V``, the number of visual words."""
        return int(self.centers.shape[0])

    @property
    def descriptor_dim(self) -> int:
        """``D``, the dimensionality of one local descriptor."""
        return int(self.centers.shape[1])

    def check_descriptors(self, descriptors: np.ndarray) -> np.ndarray:
        """Validate a descriptor block against this vocabulary and return it as float32.

        Raises
        ------
        ValueError
            If the array is not 2-D or its width differs from
            :attr:`descriptor_dim` -- e.g. feeding 384-d OpponentSIFT to a 128-d
            SIFT codebook.
        """
        array = np.asarray(descriptors)
        if array.ndim != 2:
            raise ValueError(f"descriptors must be (K, D), got shape {array.shape}")
        if array.shape[1] != self.descriptor_dim:
            raise ValueError(
                f"descriptor width {array.shape[1]} does not match the "
                f"{self.descriptor_type!r} vocabulary's dimension {self.descriptor_dim}; "
                "each descriptor type needs its own codebook"
            )
        return array.astype(np.float32, copy=False)

    def assign(
        self, descriptors: np.ndarray, chunk_size: int = DEFAULT_CHUNK_SIZE
    ) -> np.ndarray:
        """Hard-assign descriptors to their nearest word (see :func:`assign_words`)."""
        return assign_words(descriptors, self, chunk_size=chunk_size)

    def describe(self) -> str:
        """One-line summary."""
        return (
            f"{self.descriptor_type} vocabulary: centers={self.centers.shape} "
            f"metric={self.metric} seed={self.seed}"
        )


def sample_descriptors(
    sources: Iterable[np.ndarray],
    *,
    max_descriptors: int = VOCABULARY_SAMPLE_SIZE,
    max_per_source: int | None = None,
    seed: int = 0,
    descriptor_dim: int | None = None,
) -> np.ndarray:
    """Draw a bounded, reproducible sample of descriptors for codebook training.

    Reference
    ---------
    TPAMI 2010, Section IV: the codebook comes from "200,000 randomly sampled
    descriptors from the set of images available for training".  The paper
    specifies the *count*; it does not say how the draw is spread over images.

    IMPLEMENTATION NOTE:
        Reservoir sampling is used so the pass over the sources is single and
        streaming -- a VOC-scale run produces far more descriptors than fit in
        memory, and the alternative (concatenate everything, then subsample)
        would need tens of gigabytes.  The result is a uniform sample of all
        descriptors seen, which is the natural reading of "randomly sampled
        descriptors from the set of images".  ``max_per_source`` additionally
        caps the contribution of any single image, which the paper does not
        mention; it defaults to off.

    Parameters
    ----------
    sources : iterable of numpy.ndarray
        Each item is a ``(K_i, D)`` descriptor block, e.g. one image or one
        proposal.  Consumed lazily, so a generator that loads cached files one at
        a time is fine.  Empty blocks are skipped.
    max_descriptors : int
        Size of the sample; the paper's 200,000.
    max_per_source : int or None
        Optional per-source cap applied before the reservoir.
    seed : int
        Seed of the ``numpy.random.Generator``; a fixed seed makes the sample
        exactly reproducible.
    descriptor_dim : int or None
        Expected ``D``; inferred from the first block when ``None``.  Blocks of a
        different width are rejected rather than silently skipped.

    Returns
    -------
    numpy.ndarray
        Shape ``(N, D)`` float32 with ``N <= max_descriptors``; ``(0, D)`` if the
        sources yield nothing (and ``(0, 0)`` if ``D`` is unknown).

    Complexity
    ----------
    ``O(total descriptors)`` time, ``O(max_descriptors * D)`` memory.
    """
    if max_descriptors <= 0:
        raise ValueError(f"max_descriptors must be positive, got {max_descriptors}")
    if max_per_source is not None and max_per_source <= 0:
        raise ValueError(f"max_per_source must be positive, got {max_per_source}")

    rng = np.random.default_rng(seed)
    reservoir: np.ndarray | None = None
    filled = 0
    seen = 0

    for block in sources:
        array = np.asarray(block, dtype=np.float32)
        if array.ndim != 2:
            raise ValueError(f"each source must be (K, D), got shape {array.shape}")
        if array.shape[0] == 0:
            continue
        if descriptor_dim is None:
            descriptor_dim = int(array.shape[1])
        elif array.shape[1] != descriptor_dim:
            raise ValueError(
                f"descriptor width {array.shape[1]} does not match {descriptor_dim} "
                "seen earlier; do not mix descriptor types in one vocabulary"
            )
        if max_per_source is not None and array.shape[0] > max_per_source:
            picked = rng.choice(array.shape[0], size=max_per_source, replace=False)
            array = array[np.sort(picked)]

        if reservoir is None:
            reservoir = np.empty((max_descriptors, descriptor_dim), dtype=np.float32)

        # Phase 1: fill the reservoir.
        take = min(max_descriptors - filled, array.shape[0])
        if take > 0:
            reservoir[filled : filled + take] = array[:take]
            filled += take
            seen += take
            array = array[take:]
        if array.shape[0] == 0:
            continue

        # Phase 2: classic reservoir sampling, vectorised over the block. The
        # j-th remaining row is the (seen + j)-th element overall and survives
        # with probability max_descriptors / (seen + j + 1); a surviving row
        # overwrites a uniformly chosen slot. Duplicate targets resolve to the
        # last write, which is the same outcome as the sequential algorithm.
        arrival = seen + np.arange(array.shape[0], dtype=np.int64)
        positions = (rng.random(array.shape[0]) * (arrival + 1)).astype(np.int64)
        survives = positions < max_descriptors
        if np.any(survives):
            reservoir[positions[survives]] = array[survives]
        seen += array.shape[0]

    if reservoir is None:
        return np.zeros((0, descriptor_dim or 0), dtype=np.float32)
    return reservoir[:filled]


def build_vocabulary(
    descriptors: np.ndarray,
    size: int = ICCV2011_VOCABULARY_SIZE,
    descriptor_type: str = "sift",
    *,
    method: str = "kmeans",
    seed: int = 0,
    n_init: int = 3,
    max_iter: int = 300,
    batch_size: int = 1024,
) -> VisualVocabulary:
    """Learn a visual vocabulary by k-means clustering of training descriptors.

    Reference
    ---------
    TPAMI 2010, Section IV: "The visual codebook is constructed by applying
    k-means clustering to 200,000 randomly sampled descriptors from the set of
    images available for training."  Sizes: 4,096 (ICCV 2011) or 4,000
    (IJCV 2013).

    Parameters
    ----------
    descriptors : numpy.ndarray
        Shape ``(N, D)`` training descriptors, typically from
        :func:`sample_descriptors`.
    size : int
        ``V``, the number of visual words.  Must not exceed ``N``.
    descriptor_type : str
        Recorded on the vocabulary so mismatched descriptors are caught later.
    method : str
        ``"kmeans"`` (exact Lloyd, the default) or ``"minibatch_kmeans"``.
    seed : int
        Passed to scikit-learn as ``random_state``.
    n_init : int
        Number of restarts, passed explicitly rather than relying on the
        scikit-learn default, which has changed between versions.
    max_iter, batch_size : int
        Iteration cap, and mini-batch size for ``"minibatch_kmeans"``.

    Returns
    -------
    VisualVocabulary
        With ``centers`` of shape ``(V, D)`` float32.

    Complexity
    ----------
    Dominated by k-means: ``O(iterations * N * V * D)`` for exact Lloyd, which is
    why the mini-batch variant exists for the paper-scale case
    (``N = 200,000``, ``V = 4,000``, ``D = 384``).
    """
    if method not in CLUSTERING_METHODS:
        raise ValueError(f"method must be one of {CLUSTERING_METHODS}, got {method!r}")
    array = np.asarray(descriptors, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"descriptors must be (N, D), got shape {array.shape}")
    if size <= 0:
        raise ValueError(f"size must be positive, got {size}")
    if array.shape[0] < size:
        raise ValueError(
            f"cannot learn {size} visual words from {array.shape[0]} descriptors; "
            "sample more descriptors or reduce the vocabulary size"
        )
    if not np.all(np.isfinite(array)):
        raise ValueError("training descriptors contain non-finite values")

    # Delegated: the k-means optimisation only.  See the module docstring.
    if method == "kmeans":
        from sklearn.cluster import KMeans

        estimator = KMeans(
            n_clusters=size,
            init="k-means++",
            n_init=n_init,
            max_iter=max_iter,
            random_state=seed,
        )
    else:
        from sklearn.cluster import MiniBatchKMeans

        estimator = MiniBatchKMeans(
            n_clusters=size,
            init="k-means++",
            n_init=n_init,
            max_iter=max_iter,
            batch_size=batch_size,
            random_state=seed,
        )
    estimator.fit(array)

    return VisualVocabulary(
        centers=np.asarray(estimator.cluster_centers_, dtype=np.float32),
        descriptor_type=descriptor_type,
        seed=seed,
        metadata={
            "method": method,
            "n_init": str(n_init),
            "max_iter": str(max_iter),
            "num_training_descriptors": str(array.shape[0]),
        },
    )


def assign_words(
    descriptors: np.ndarray,
    vocabulary: VisualVocabulary,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> np.ndarray:
    """Hard-assign each descriptor to its Euclidean-nearest visual word.

    Reference
    ---------
    TPAMI 2010, Section IV: "A descriptor is assigned to the codebook element
    which is closest in Euclidian space."  Hard assignment -- one word per
    descriptor, no soft/kernel codebook weighting.

    Mathematical definition
    -----------------------
    ``word_i = argmin_j ||d_i - c_j||^2``, expanded as::

        ||d - c||^2 = ||d||^2 + ||c||^2 - 2 d.c

    ``||d||^2`` is constant across ``j`` and is dropped, so the argmin is taken
    over ``||c_j||^2 - 2 d.c_j``.  That keeps the work to one matrix product and
    avoids materialising any ``(K, V, D)`` tensor.

    Tie-breaking
    ------------
    IMPLEMENTATION NOTE:
        Neither source says what happens when a descriptor is exactly equidistant
        from two centres.  ``numpy.argmin`` returns the **lowest index**, which
        is deterministic and is what this function guarantees and tests.

    Parameters
    ----------
    descriptors : numpy.ndarray
        Shape ``(K, D)``.  ``K = 0`` is allowed.
    vocabulary : VisualVocabulary
        Its ``descriptor_dim`` must equal ``D``.
    chunk_size : int
        Rows processed at a time.  The result does not depend on it.

    Returns
    -------
    numpy.ndarray
        Shape ``(K,)``, dtype int32, values in ``[0, V)``.  ``(0,)`` for an empty
        input.

    Complexity
    ----------
    ``O(K * V * D)`` time -- the dominant cost of encoding an image, and *not*
    removed by the bag-of-words step that follows.  Temporary memory is
    ``O(chunk_size * V)`` for the distance block plus ``O(V)`` for the cached
    centre norms, instead of ``O(K * V)`` for the whole set at once.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    array = vocabulary.check_descriptors(descriptors)
    num_descriptors = array.shape[0]
    if num_descriptors == 0:
        return np.zeros((0,), dtype=np.int32)

    centers = vocabulary.centers.astype(np.float64)
    center_norms = np.einsum("ij,ij->i", centers, centers)  # ||c_j||^2, shape (V,)

    word_ids = np.empty(num_descriptors, dtype=np.int32)
    for start in range(0, num_descriptors, chunk_size):
        block = array[start : start + chunk_size].astype(np.float64)
        # ||d||^2 is omitted: it shifts every column of a row equally.
        scores = center_norms[np.newaxis, :] - 2.0 * (block @ centers.T)
        word_ids[start : start + block.shape[0]] = np.argmin(scores, axis=1)
    return word_ids


def save_vocabulary(vocabulary: VisualVocabulary, path: str | Path) -> Path:
    """Write a vocabulary to a portable ``.npz`` checkpoint.

    IMPLEMENTATION NOTE:
        The checkpoint holds the centres and a small JSON blob of metadata -- no
        pickled scikit-learn estimator.  A fitted ``KMeans`` object carries
        version-specific internals that would tie the checkpoint to one
        scikit-learn release, while everything needed downstream is the ``(V, D)``
        centre matrix.

    Parameters
    ----------
    vocabulary : VisualVocabulary
    path : str or Path
        Destination; parent directories are created.

    Returns
    -------
    pathlib.Path
        The path written.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        destination,
        centers=vocabulary.centers,
        descriptor_type=np.array(vocabulary.descriptor_type),
        metric=np.array(vocabulary.metric),
        seed=np.array(-1 if vocabulary.seed is None else vocabulary.seed),
        has_seed=np.array(vocabulary.seed is not None),
        metadata=np.array(json.dumps(vocabulary.metadata, sort_keys=True)),
    )
    return destination


def load_vocabulary(path: str | Path) -> VisualVocabulary:
    """Read a vocabulary written by :func:`save_vocabulary`.

    Returns
    -------
    VisualVocabulary
        With ``centers``, ``descriptor_type``, ``metric``, ``seed`` and
        ``metadata`` restored exactly.
    """
    with np.load(Path(path), allow_pickle=False) as data:
        seed = int(data["seed"]) if bool(data["has_seed"]) else None
        return VisualVocabulary(
            centers=data["centers"],
            descriptor_type=str(data["descriptor_type"]),
            metric=str(data["metric"]),
            seed=seed,
            metadata=json.loads(str(data["metadata"])),
        )


def iter_descriptor_files(
    paths: Iterable[str | Path], key: str = "descriptors"
) -> Iterator[np.ndarray]:
    """Yield descriptor blocks from cached ``.npy`` / ``.npz`` files, one at a time.

    Lets :func:`sample_descriptors` stream a descriptor cache without loading it
    all into memory, and keeps the vocabulary code independent of how the cache
    was produced.

    Parameters
    ----------
    paths : iterable of str or Path
        ``.npy`` files (the array itself) or ``.npz`` files (the array stored
        under ``key``).
    key : str
        Array name inside an ``.npz``.

    Yields
    ------
    numpy.ndarray
        Shape ``(K_i, D)``.
    """
    for path in paths:
        file_path = Path(path)
        if file_path.suffix == ".npz":
            with np.load(file_path, allow_pickle=False) as data:
                yield np.asarray(data[key])
        else:
            yield np.asarray(np.load(file_path, allow_pickle=False))
