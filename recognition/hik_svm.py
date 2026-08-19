"""Phase 10: the histogram-intersection kernel and the one-vs-rest SVM.

Sources
-------
* van de Sande et al., ICCV 2011, Section 4: "As classifier we employ a Support
  Vector Machine with a histogram intersection kernel using [24].  We use the
  fast, approximate classification strategy of [19]."  ([24] = Sonnenburg et al.,
  the Shogun toolbox; [19] = Maji, Berg & Malik.)
* Uijlings et al., IJCV 2013, Section 4: the same, naming the library --
  "a Support Vector Machine with a histogram intersection kernel using the Shogun
  Toolbox [28].  To apply the trained classifier, we use the fast, approximate
  classification strategy of [22]".
* van de Sande, Gevers & Snoek, TPAMI 2010, eq. (20) and the paragraph after it,
  for how the spatial-pyramid cells enter the kernel as separately weighted
  features.

IMPLEMENTATION NOTE (fast approximate classification is NOT this phase):
    Both papers apply the trained model with the approximation of Maji, Berg &
    Malik ("Classification using intersection kernel support vector machines is
    efficient"), which replaces the exact sum over support vectors with a
    piecewise-linear lookup per dimension.  That is a *test-time* optimisation
    and is deliberately not implemented here; :meth:`HIKSVMModel.decision_function`
    computes the **exact** kernel expansion.  Exact and approximate scores are not
    the same thing and this module never claims otherwise.

Kernel
------
Histogram intersection over non-negative features::

    K(x, y) = sum_i min(x_i, y_i)

With a spatial pyramid the cells are separate features, combined with the
weights of TPAMI 2010 (1 for the whole region, ``1/(rows*cols)`` per cell of a
subdivided level)::

    K(x, y) = sum_cells w_cell * sum_{i in cell} min(x_i, y_i)
            = sum_i w(i) * min(x_i, y_i)

The second form is what is computed: expanding the per-cell weight to a
per-dimension weight vector makes the weighted kernel one pass over the feature,
identical in value and far cheaper than slicing 30 cells apart.  Phase 9 stores
the feature *unweighted* precisely so this stage can apply the weights; the two
must not both do it.

Descriptor families
-------------------
The three families are concatenated into one feature vector (Phase 9), and a
single histogram intersection over the concatenation equals the sum of the
per-family intersections, because ``min`` acts element-wise and the blocks are
disjoint.  No learned per-family weights exist in either paper, so none are
introduced; :func:`spatial_kernel_weights` simply tiles the cell weights across
the families.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from recognition.spatial_pyramid import SpatialPyramid

__all__ = [
    "DEFAULT_C",
    "histogram_intersection",
    "histogram_intersection_matrix",
    "spatial_kernel_weights",
    "HIKSVMModel",
    "train_hik_svm",
    "train_one_vs_rest",
    "save_model",
    "load_model",
]

#: Regularisation constant.
#:
#: IMPLEMENTATION NOTE:
#:     Neither Selective Search paper states ``C``.  TPAMI 2010 (the recognition
#:     software) says only that "The cost parameter is optimized using 3-fold
#:     cross-validation with a parameter range of 2^-4 through 2^4", which is a
#:     search procedure rather than a value.  ``1.0`` is used as the default here
#:     and is a project decision; a cross-validated sweep belongs to an
#:     experiment, not to a hard-coded constant.
DEFAULT_C = 1.0

#: Rows per chunk when building a kernel matrix.
DEFAULT_CHUNK_SIZE = 256


def _validate_features(features: np.ndarray, name: str = "features") -> np.ndarray:
    """Check the histogram-feature contract: 2-D, finite, non-negative."""
    array = np.asarray(features)
    if array.ndim != 2:
        raise ValueError(f"{name} must be (N, D), got shape {array.shape}")
    if array.size:
        if not np.all(np.isfinite(array)):
            raise ValueError(f"{name} contain non-finite values (NaN or Inf)")
        if np.any(array < 0.0):
            raise ValueError(
                f"{name} contain negative values; the histogram intersection kernel "
                "is only a valid (Mercer) kernel for non-negative histogram features"
            )
    return array.astype(np.float32, copy=False)


def histogram_intersection(
    x: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None
) -> float:
    """Histogram intersection between two feature vectors.

    Mathematical definition
    -----------------------
    ``K(x, y) = sum_i w_i * min(x_i, y_i)``, with ``w_i = 1`` when no weights are
    given -- the plain ``sum_i min(x_i, y_i)`` of ICCV 2011's "histogram
    intersection kernel".

    Parameters
    ----------
    x, y : numpy.ndarray
        Shape ``(D,)``, non-negative.
    weights : numpy.ndarray or None
        Shape ``(D,)``, per-dimension weights (see
        :func:`spatial_kernel_weights`).

    Returns
    -------
    float

    Complexity
    ----------
    ``O(D)``.
    """
    first = np.asarray(x, dtype=np.float64).reshape(-1)
    second = np.asarray(y, dtype=np.float64).reshape(-1)
    if first.shape != second.shape:
        raise ValueError(f"feature lengths disagree: {first.shape} vs {second.shape}")
    minimum = np.minimum(first, second)
    if weights is None:
        return float(minimum.sum())
    weight_array = np.asarray(weights, dtype=np.float64).reshape(-1)
    if weight_array.shape != first.shape:
        raise ValueError(
            f"weights have length {weight_array.shape[0]} but features have {first.shape[0]}"
        )
    return float((weight_array * minimum).sum())


def histogram_intersection_matrix(
    features_a: np.ndarray,
    features_b: np.ndarray,
    weights: np.ndarray | None = None,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> np.ndarray:
    """Kernel matrix ``K[n, m] = sum_i w_i min(A[n, i], B[m, i])``.

    Parameters
    ----------
    features_a : numpy.ndarray
        Shape ``(N, D)``, non-negative.
    features_b : numpy.ndarray
        Shape ``(M, D)``.
    weights : numpy.ndarray or None
        Shape ``(D,)``.
    chunk_size : int
        Rows of ``A`` processed at a time.  Does not change the result.

    Returns
    -------
    numpy.ndarray
        Shape ``(N, M)``, float64.

    Complexity
    ----------
    ``O(N * M * D)`` time -- unavoidable for histogram intersection, which has no
    inner-product shortcut like the Euclidean expansion.  Peak temporary memory
    is ``O(chunk_size * M * D)``, not ``O(N * M * D)``: the ``(chunk, M, D)``
    broadcast is the reason chunking exists here.

    Notes
    -----
    This cost is exactly why the papers argue the point they do: Selective Search
    hands the classifier ~2,000 windows instead of ~100,000 sliding-window
    locations, which is what makes a kernel this expensive affordable at all.
    """
    first = _validate_features(features_a, "features_a")
    second = _validate_features(features_b, "features_b")
    if first.shape[1] != second.shape[1]:
        raise ValueError(
            f"feature widths disagree: {first.shape[1]} vs {second.shape[1]}"
        )
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    weight_array: np.ndarray | None = None
    if weights is not None:
        weight_array = np.asarray(weights, dtype=np.float64).reshape(-1)
        if weight_array.shape[0] != first.shape[1]:
            raise ValueError(
                f"weights have length {weight_array.shape[0]} but features have "
                f"{first.shape[1]} dimensions"
            )

    kernel = np.empty((first.shape[0], second.shape[0]), dtype=np.float64)
    reference = second.astype(np.float64)
    for start in range(0, first.shape[0], chunk_size):
        block = first[start : start + chunk_size].astype(np.float64)
        minima = np.minimum(block[:, None, :], reference[None, :, :])
        if weight_array is None:
            kernel[start : start + block.shape[0]] = minima.sum(axis=2)
        else:
            kernel[start : start + block.shape[0]] = minima @ weight_array
    return kernel


def spatial_kernel_weights(
    pyramid: SpatialPyramid, vocabulary_size: int, num_families: int = 1
) -> np.ndarray:
    """Expand per-cell pyramid weights to one weight per feature dimension.

    Reference
    ---------
    TPAMI 2010, eq. (20) and the following paragraph: the spatial cells are
    separate features in the kernel, "in a 2x2 subdivision of the image, feature
    vectors are extracted for each image quarter with a weight of 1/4 for each
    quarter [...] the feature vector for the entire image has a weight of 1".

    Parameters
    ----------
    pyramid : SpatialPyramid
        The Phase 9 layout the features were pooled with.
    vocabulary_size : int
        ``V``; each cell occupies ``V`` consecutive dimensions.
    num_families : int
        Number of descriptor families concatenated, each contributing a full
        ``C * V`` block in the same cell order.

    Returns
    -------
    numpy.ndarray
        Shape ``(num_families * C * V,)``, float64.

    Notes
    -----
    Weights are **not** normalised to sum to one here.  TPAMI eq. (20) divides by
    ``sum_j w_j`` inside the kernel; for an SVM that global factor is absorbed by
    the learned ``C``/dual coefficients, so leaving it out changes nothing except
    the scale of the margin.  This is stated so the difference from eq. (20) is
    visible rather than silent.
    """
    if num_families <= 0:
        raise ValueError(f"num_families must be positive, got {num_families}")
    per_family = np.repeat(pyramid.cell_weights, vocabulary_size)
    return np.tile(per_family, num_families)


@dataclass
class HIKSVMModel:
    """A trained one-vs-rest histogram-intersection-kernel SVM for one class.

    The model is stored as the *explicit kernel expansion* rather than as a
    pickled estimator::

        f(x) = sum_s alpha_s * K(x, sv_s) + b

    Attributes
    ----------
    class_name : str
        The class this classifier is the "one" of in one-vs-rest.
    support_features : numpy.ndarray
        Shape ``(S, D)``, float32 -- the support vectors' feature rows.
    dual_coefficients : numpy.ndarray
        Shape ``(S,)``, float64 -- scikit-learn's ``dual_coef_``, i.e. the signed
        ``alpha_s * y_s``.
    intercept : float
        ``b``.
    feature_dimension : int
        ``D``.
    kernel_weights : numpy.ndarray or None
        Shape ``(D,)`` per-dimension weights used by the kernel, or ``None`` for
        a plain unweighted histogram intersection.
    metadata : dict[str, str]
        Provenance: ``C``, training-set sizes, the spatial layout, etc.
    """

    class_name: str
    support_features: np.ndarray
    dual_coefficients: np.ndarray
    intercept: float
    feature_dimension: int
    kernel_weights: np.ndarray | None = None
    metadata: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.support_features.ndim != 2:
            raise ValueError(
                f"support_features must be (S, D), got {self.support_features.shape}"
            )
        if self.support_features.shape[0] != self.dual_coefficients.shape[0]:
            raise ValueError(
                f"{self.support_features.shape[0]} support vectors but "
                f"{self.dual_coefficients.shape[0]} dual coefficients"
            )
        if self.support_features.shape[1] != self.feature_dimension:
            raise ValueError(
                f"support_features width {self.support_features.shape[1]} does not "
                f"match feature_dimension {self.feature_dimension}"
            )

    @property
    def num_support_vectors(self) -> int:
        """``S``."""
        return int(self.support_features.shape[0])

    def decision_function(
        self, features: np.ndarray, *, chunk_size: int = DEFAULT_CHUNK_SIZE
    ) -> np.ndarray:
        """Signed distance to the decision boundary, one score per row.

        Mathematical definition
        -----------------------
        ``f(x) = sum_s alpha_s K(x, sv_s) + b`` with the same (optionally
        weighted) histogram-intersection kernel used for training.  Positive
        means "this class", negative means "not this class"; the magnitude is a
        margin.

        **This is not the Phase 6 proposal priority.**
        :attr:`selective_search.proposals.Proposal.priority` is the Selective
        Search *ranking* key ``RND * i``, where lower is better and no classifier
        is involved.  This is a class-conditional confidence where *higher* is
        better.  The two are unrelated and must never be compared or sorted
        together.

        Parameters
        ----------
        features : numpy.ndarray
            Shape ``(N, D)``, non-negative histograms.
        chunk_size : int
            Kernel-matrix chunking; does not change the result.

        Returns
        -------
        numpy.ndarray
            Shape ``(N,)``, float64.

        Complexity
        ----------
        ``O(N * S * D)`` -- the exact expansion.  The papers use the
        piecewise-linear approximation of Maji et al. at test time instead; see
        the module docstring.
        """
        array = _validate_features(features)
        if array.shape[1] != self.feature_dimension:
            raise ValueError(
                f"features have width {array.shape[1]} but the model expects "
                f"{self.feature_dimension}"
            )
        if array.shape[0] == 0:
            return np.zeros((0,), dtype=np.float64)
        kernel = histogram_intersection_matrix(
            array, self.support_features, self.kernel_weights, chunk_size=chunk_size
        )
        return kernel @ self.dual_coefficients + self.intercept

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Return ``+1`` where :meth:`decision_function` is positive, else ``-1``."""
        return np.where(self.decision_function(features) > 0.0, 1, -1).astype(np.int32)

    def describe(self) -> str:
        """One-line summary."""
        return (
            f"HIK SVM [{self.class_name}]: D={self.feature_dimension} "
            f"support vectors={self.num_support_vectors} "
            f"weighted={'yes' if self.kernel_weights is not None else 'no'}"
        )


def train_hik_svm(
    features: np.ndarray,
    labels: np.ndarray,
    class_name: str,
    *,
    kernel_weights: np.ndarray | None = None,
    C: float = DEFAULT_C,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    metadata: Mapping[str, str] | None = None,
) -> HIKSVMModel:
    """Train one binary histogram-intersection-kernel SVM.

    Reference
    ---------
    ICCV 2011, Section 4: "a Support Vector Machine with a histogram intersection
    kernel".

    IMPLEMENTATION NOTE (what is delegated):
        The **kernel is computed here**; only the dual quadratic-programme is
        delegated, to ``sklearn.svm.SVC(kernel="precomputed")``, which is
        libsvm's SMO solver -- the same family of solver Shogun uses.  The kernel
        is never replaced by a linear, RBF or chi-square substitute.  The fitted
        estimator is not retained: its support vectors and dual coefficients are
        extracted so the model is a plain array checkpoint.

    Parameters
    ----------
    features : numpy.ndarray
        Shape ``(N, D)``, non-negative.
    labels : numpy.ndarray
        Shape ``(N,)``, ``+1`` for the class and ``-1`` otherwise.  Both must be
        present.
    class_name : str
    kernel_weights : numpy.ndarray or None
        Per-dimension weights from :func:`spatial_kernel_weights`.
    C : float
        SVM regularisation; see :data:`DEFAULT_C`.
    chunk_size : int
    metadata : mapping or None
        Extra provenance stored on the model.

    Returns
    -------
    HIKSVMModel

    Complexity
    ----------
    ``O(N^2 * D)`` to build the Gram matrix (the dominant term for a large
    feature dimension) plus the solver's ``O(N^2)``-ish dual optimisation.  Peak
    memory is ``O(N^2)`` for the Gram matrix and ``O(chunk * N * D)`` for the
    temporaries.
    """
    array = _validate_features(features)
    label_array = np.asarray(labels).reshape(-1)
    if label_array.shape[0] != array.shape[0]:
        raise ValueError(
            f"{array.shape[0]} feature rows but {label_array.shape[0]} labels"
        )
    if array.shape[0] == 0:
        raise ValueError("cannot train on an empty training set")
    unique_labels = set(np.unique(label_array).tolist())
    if not unique_labels <= {-1, 1}:
        raise ValueError(f"labels must be +1 or -1, got {sorted(unique_labels)}")
    if unique_labels != {-1, 1}:
        raise ValueError(
            f"class {class_name!r} needs both positive and negative examples, got only "
            f"{sorted(unique_labels)}"
        )

    from sklearn.svm import SVC

    gram = histogram_intersection_matrix(
        array, array, kernel_weights, chunk_size=chunk_size
    )
    estimator = SVC(C=C, kernel="precomputed")
    estimator.fit(gram, label_array)

    support = np.asarray(estimator.support_, dtype=np.int64)
    return HIKSVMModel(
        class_name=class_name,
        support_features=array[support],
        dual_coefficients=np.asarray(estimator.dual_coef_, dtype=np.float64).reshape(-1),
        intercept=float(np.asarray(estimator.intercept_).reshape(-1)[0]),
        feature_dimension=int(array.shape[1]),
        kernel_weights=(
            None if kernel_weights is None else np.asarray(kernel_weights, dtype=np.float64)
        ),
        metadata={
            "C": str(C),
            "num_positives": str(int(np.sum(label_array == 1))),
            "num_negatives": str(int(np.sum(label_array == -1))),
            "num_training": str(int(array.shape[0])),
            **(dict(metadata) if metadata else {}),
        },
    )


def train_one_vs_rest(
    features: np.ndarray,
    labels_per_class: Mapping[str, np.ndarray],
    *,
    kernel_weights: np.ndarray | None = None,
    C: float = DEFAULT_C,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, HIKSVMModel]:
    """Train one binary classifier per class over a shared feature matrix.

    Reference
    ---------
    The historical detector is class-specific: ICCV 2011 trains per class ("the
    initial positive examples consist of all ground truth object windows" of that
    class) and applies "the learned models" separately.  There is no multiclass
    softmax anywhere in the pipeline.

    Parameters
    ----------
    features : numpy.ndarray
        Shape ``(N, D)`` shared by every class.
    labels_per_class : mapping of str to numpy.ndarray
        Class name -> ``(N,)`` array of ``+1`` / ``-1``.
    kernel_weights, C, chunk_size
        As for :func:`train_hik_svm`.

    Returns
    -------
    dict[str, HIKSVMModel]
        One model per class, in the order the classes were given.

    Complexity
    ----------
    The Gram matrix is rebuilt per class, so ``O(K_classes * N^2 * D)``; a shared
    Gram matrix would help when all classes share the same rows, which is not
    generally the case once per-class negatives differ.
    """
    if not labels_per_class:
        raise ValueError("no classes to train")
    return {
        class_name: train_hik_svm(
            features,
            labels,
            class_name,
            kernel_weights=kernel_weights,
            C=C,
            chunk_size=chunk_size,
        )
        for class_name, labels in labels_per_class.items()
    }


def save_model(model: HIKSVMModel, path: str | Path) -> Path:
    """Write a model to a portable ``.npz`` checkpoint.

    IMPLEMENTATION NOTE:
        Like the Phase 8 vocabulary and unlike a joblib dump, this checkpoint
        contains **only arrays and JSON** -- support-vector features, dual
        coefficients, the intercept and the kernel weights.  That is sufficient
        because :meth:`HIKSVMModel.decision_function` evaluates the kernel
        expansion itself, so no scikit-learn estimator state (which is tied to a
        library version) has to be preserved.  It loads with
        ``allow_pickle=False``.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        destination,
        class_name=np.array(model.class_name),
        support_features=model.support_features,
        dual_coefficients=model.dual_coefficients,
        intercept=np.array(model.intercept),
        feature_dimension=np.array(model.feature_dimension),
        has_kernel_weights=np.array(model.kernel_weights is not None),
        kernel_weights=(
            model.kernel_weights
            if model.kernel_weights is not None
            else np.zeros(0, dtype=np.float64)
        ),
        metadata=np.array(json.dumps(model.metadata, sort_keys=True)),
    )
    return destination


def load_model(path: str | Path) -> HIKSVMModel:
    """Read a model written by :func:`save_model`."""
    with np.load(Path(path), allow_pickle=False) as data:
        weights = data["kernel_weights"] if bool(data["has_kernel_weights"]) else None
        return HIKSVMModel(
            class_name=str(data["class_name"]),
            support_features=data["support_features"],
            dual_coefficients=data["dual_coefficients"],
            intercept=float(data["intercept"]),
            feature_dimension=int(data["feature_dimension"]),
            kernel_weights=weights,
            metadata=json.loads(str(data["metadata"])),
        )


def save_models(models: Mapping[str, HIKSVMModel], directory: str | Path) -> list[Path]:
    """Write one checkpoint per class into ``directory``; returns the paths."""
    target = Path(directory)
    return [save_model(model, target / f"{name}.npz") for name, model in models.items()]


def load_models(paths: Sequence[str | Path]) -> dict[str, HIKSVMModel]:
    """Load several class models, keyed by their stored class name."""
    models = [load_model(path) for path in paths]
    return {model.class_name: model for model in models}
