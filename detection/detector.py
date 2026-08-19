"""Phase 11: the test-time detector.

Four different numbers, four different meanings
-----------------------------------------------
The pipeline now carries several scalars that are easy to conflate, so they are
named apart everywhere:

=========================  ==========================================  ==========
quantity                   meaning                                     direction
=========================  ==========================================  ==========
``Proposal.priority``      Selective Search ranking ``RND * i``          lower is
  (Phase 6)                -- geometry and hierarchy position only,      better
                           no classifier involved
``bag-of-words feature``   a histogram, not a score at all               --
  (Phases 8-9)
``Detection.score``        SVM margin for one class                      higher is
  (Phase 10-11)                                                          better
``suppression overlap``    IoU between two detections                    --
  (this module)
=========================  ==========================================  ==========

The final ranking is by **classifier score alone**.  ICCV 2011, Section 4: "The
windows are sorted by classifier score while windows which have more than 30%
overlap with a higher scoring window are considered near-duplicates and are
removed."  The proposal priority plays no part at test time; it is carried on the
detection purely as provenance, and combining the two would be an invention.

Source
------
ICCV 2011 / IJCV 2013, Section 4:

    "For the test set, the final model is applied to **all** locations generated
     by our selective search.  The windows are sorted by classifier score while
     windows which have more than 30% overlap with a higher scoring window are
     considered near-duplicates and are removed."

IMPLEMENTATION NOTE (no proposal budget):
    "all locations" -- there is no top-N cut before classification.  A
    ``max_proposals`` argument exists for experiments and defaults to ``None``,
    the paper's behaviour.  The familiar "top 2000 proposals" is an R-CNN-era
    convention and is deliberately not baked in here.

IMPLEMENTATION NOTE (no score threshold):
    SVM decision values are margins, not probabilities.  The papers keep the
    whole ranked list -- which is also what average precision needs -- so no
    confidence cutoff is applied.  ``min_score`` is available for callers who
    want one.

IMPLEMENTATION NOTE (per-class suppression):
    The models are class-specific and the quoted sentence describes sorting "the
    windows" for one applied model, so suppression runs **within a class**.
    Nothing in either paper suppresses a detection of one class because it
    overlaps a detection of another, and this module does not either.

No decoder
----------
The image is never reconstructed.  Detection produces coordinates into the
original ``(H, W, 3)`` array; drawing them (``visualization.proposals.draw_boxes``)
paints on a *copy*.  There is no inverse transform anywhere in this pipeline.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field

import numpy as np

from detection.bbox import BOX_DTYPE, validate_boxes
from detection.duplicate_removal import (
    DETECTION_OVERLAP_THRESHOLD,
    suppress_duplicate_detections,
)
from recognition.hik_svm import HIKSVMModel

__all__ = [
    "Detection",
    "DetectionSet",
    "detect_class",
    "detect",
]


@dataclass(frozen=True)
class Detection:
    """One scored, class-specific box.

    Attributes
    ----------
    box : numpy.ndarray
        Shape ``(4,)``, internal ``[x1, y1, x2, y2)``.
    class_name : str
    score : float
        Classifier margin; **higher is better**.  Not a probability.
    proposal_index : int
        Row of the proposal array it came from.
    proposal_priority : float or None
        The Phase 6 ranking key of that proposal, carried as provenance only --
        it does **not** influence the detection ranking.
    """

    box: np.ndarray
    class_name: str
    score: float
    proposal_index: int
    proposal_priority: float | None = None


@dataclass
class DetectionSet:
    """Detections for one image, ordered by descending score within each class.

    Attributes
    ----------
    detections : list[Detection]
    image_id : str
    """

    detections: list[Detection] = field(default_factory=list)
    image_id: str = ""

    def __len__(self) -> int:
        return len(self.detections)

    def __iter__(self) -> Iterator[Detection]:
        return iter(self.detections)

    def __getitem__(self, index: int) -> Detection:
        return self.detections[index]

    @property
    def boxes(self) -> np.ndarray:
        """Shape ``(N, 4)``, int32."""
        if not self.detections:
            return np.zeros((0, 4), dtype=BOX_DTYPE)
        return np.stack([np.asarray(d.box) for d in self.detections]).astype(BOX_DTYPE)

    @property
    def scores(self) -> np.ndarray:
        """Shape ``(N,)``, float64 -- classifier margins, higher is better."""
        return np.asarray([d.score for d in self.detections], dtype=np.float64)

    @property
    def labels(self) -> tuple[str, ...]:
        """Per-detection class name."""
        return tuple(d.class_name for d in self.detections)

    def for_class(self, class_name: str) -> "DetectionSet":
        """The subset belonging to one class, order preserved."""
        return DetectionSet(
            detections=[d for d in self.detections if d.class_name == class_name],
            image_id=self.image_id,
        )

    def top_k(self, k: int) -> "DetectionSet":
        """The first ``k`` detections."""
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        return DetectionSet(detections=self.detections[:k], image_id=self.image_id)

    def describe(self) -> str:
        """One-line summary."""
        if not self.detections:
            return "detections: 0"
        classes = sorted(set(self.labels))
        return (
            f"detections: {len(self.detections)} over {len(classes)} class(es) "
            f"({', '.join(classes)}), scores "
            f"{self.scores.min():+.3f}..{self.scores.max():+.3f}"
        )


def detect_class(
    features: np.ndarray,
    boxes: np.ndarray,
    model: HIKSVMModel,
    *,
    priorities: np.ndarray | None = None,
    overlap_threshold: float = DETECTION_OVERLAP_THRESHOLD,
    min_score: float | None = None,
    max_proposals: int | None = None,
    suppress: bool = True,
    chunk_size: int = 256,
) -> DetectionSet:
    """Score every proposal with one class model and suppress near-duplicates.

    Reference
    ---------
    ICCV 2011 / IJCV 2013, Section 4 (quoted in the module docstring).

    Parameters
    ----------
    features : numpy.ndarray
        Shape ``(M, D)`` -- the Phase 9 features of this image's proposals.
    boxes : numpy.ndarray
        Shape ``(M, 4)``, aligned with ``features``.
    model : HIKSVMModel
        The class's final model (after Phase 11 retraining).
    priorities : numpy.ndarray or None
        Shape ``(M,)`` Phase 6 proposal priorities, carried through as
        provenance.  **Never** used for ranking.
    overlap_threshold : float
        The paper's 0.30; suppression needs a strictly larger overlap.
    min_score : float or None
        Optional margin floor; ``None`` (the default) keeps the whole ranked list
        as the papers do.
    max_proposals : int or None
        Optional cap applied **before** scoring, taking the first rows (i.e. the
        Phase 6 ranking order).  ``None`` reproduces "all locations".
    suppress : bool
        Set ``False`` to inspect the pre-suppression ranking.
    chunk_size : int

    Returns
    -------
    DetectionSet
        Sorted by descending score.

    Complexity
    ----------
    ``O(M * S * D)`` to score (or ``O(M * D log S)`` with the Phase 11 additive
    backend), then ``O(M log M + M * K)`` to sort and suppress.
    """
    box_array = validate_boxes(boxes)
    feature_array = np.asarray(features)
    if feature_array.ndim != 2:
        raise ValueError(f"features must be (M, D), got {feature_array.shape}")
    if feature_array.shape[0] != box_array.shape[0]:
        raise ValueError(
            f"{feature_array.shape[0]} features but {box_array.shape[0]} boxes"
        )
    priority_array = None
    if priorities is not None:
        priority_array = np.asarray(priorities, dtype=np.float64).reshape(-1)
        if priority_array.shape[0] != box_array.shape[0]:
            raise ValueError("priorities must have one entry per proposal")

    indices = np.arange(box_array.shape[0], dtype=np.int64)
    if max_proposals is not None:
        if max_proposals < 0:
            raise ValueError(f"max_proposals must be >= 0, got {max_proposals}")
        indices = indices[:max_proposals]
    if indices.shape[0] == 0:
        return DetectionSet()

    scores = model.decision_function(feature_array[indices], chunk_size=chunk_size)
    if min_score is not None:
        keep = scores >= min_score
        indices, scores = indices[keep], scores[keep]
        if indices.shape[0] == 0:
            return DetectionSet()

    if suppress:
        survivors = suppress_duplicate_detections(
            box_array[indices], scores, overlap_threshold=overlap_threshold
        )
    else:
        survivors = np.lexsort((np.arange(scores.shape[0]), -scores))

    detections = [
        Detection(
            box=box_array[indices[position]].copy(),
            class_name=model.class_name,
            score=float(scores[position]),
            proposal_index=int(indices[position]),
            proposal_priority=(
                None if priority_array is None else float(priority_array[indices[position]])
            ),
        )
        for position in survivors.tolist()
    ]
    return DetectionSet(detections=detections)


def detect(
    features: np.ndarray,
    boxes: np.ndarray,
    models: Mapping[str, HIKSVMModel],
    *,
    image_id: str = "",
    priorities: np.ndarray | None = None,
    overlap_threshold: float = DETECTION_OVERLAP_THRESHOLD,
    min_score: float | None = None,
    max_proposals: int | None = None,
    chunk_size: int = 256,
) -> DetectionSet:
    """Run every class model over one image's proposals.

    Each class is scored and suppressed **independently** -- see the module's
    IMPLEMENTATION NOTE on per-class suppression -- and the per-class results are
    concatenated in the order the models were given.

    Parameters
    ----------
    features, boxes, priorities, overlap_threshold, min_score, max_proposals,
    chunk_size
        As for :func:`detect_class`.
    models : mapping of str to HIKSVMModel
        One final model per class.
    image_id : str

    Returns
    -------
    DetectionSet
        All classes' detections; within a class they are score-ordered.

    Complexity
    ----------
    ``O(K_classes * M * S * D)``.
    """
    if not models:
        raise ValueError("no class models given")
    detections: list[Detection] = []
    for class_name, model in models.items():
        if model.class_name != class_name:
            raise ValueError(
                f"model stored under {class_name!r} reports class {model.class_name!r}"
            )
        class_detections = detect_class(
            features,
            boxes,
            model,
            priorities=priorities,
            overlap_threshold=overlap_threshold,
            min_score=min_score,
            max_proposals=max_proposals,
            chunk_size=chunk_size,
        )
        detections.extend(class_detections.detections)
    return DetectionSet(detections=detections, image_id=image_id)
