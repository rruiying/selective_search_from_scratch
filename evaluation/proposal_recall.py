"""Proposal recall -- the central Selective Search evaluation.

Reference
---------
Uijlings et al., IJCV 2013, Section 5, evaluates object hypotheses with the
Average Best Overlap and with recall under the PASCAL overlap criterion; van de
Sande et al., ICCV 2011, Section 5.1 reports recall of ground-truth objects by
the generated locations.  Both rest on the same quantity: for each ground-truth
object, the **best** overlap achieved by any proposal.

Mathematical definition
-----------------------
For ground-truth object ``g`` and proposals ``P``::

    best(g)          = max_{p in P} IoU(p, g)
    recall(t)        = |{ g : best(g) >= t }| / |G|
    ABO              = mean_g best(g)                  (Average Best Overlap)
    MABO             = mean over classes of ABO        (IJCV 2013, Section 5)

Recall as a function of the number of proposals uses the **first** ``n``
proposals in their ranked order (Phase 6), so the curve answers "how many
proposals must I keep?".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from evaluation.iou import best_overlap

__all__ = [
    "DEFAULT_IOU_THRESHOLDS",
    "DEFAULT_PROPOSAL_COUNTS",
    "ProposalRecallResult",
    "best_overlaps",
    "recall_at_threshold",
    "recall_vs_threshold",
    "recall_vs_proposal_count",
]

#: IoU grid for recall curves.  [PROJECT] the papers plot recall against the
#: PASCAL criterion (0.5) and report MABO; the grid is configurable.
DEFAULT_IOU_THRESHOLDS: tuple[float, ...] = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0)

#: Proposal budgets for the count-vs-recall curve. [PROJECT] configurable.
DEFAULT_PROPOSAL_COUNTS: tuple[int, ...] = (10, 50, 100, 500, 1000, 2000, 5000, 10000)


@dataclass
class ProposalRecallResult:
    """Recall statistics over a set of images.

    Attributes
    ----------
    best_overlaps : numpy.ndarray
        Shape ``(G,)`` -- one best-IoU per ground-truth object, pooled over
        images.
    num_objects : int
        ``G``.
    num_proposals : list[int]
        Proposals available per image, for reporting the average.
    recall : dict[float, float]
        IoU threshold -> recall.
    average_best_overlap : float
        ABO: the mean of :attr:`best_overlaps`.
    """

    best_overlaps: np.ndarray
    num_objects: int
    num_proposals: list[int] = field(default_factory=list)
    recall: dict[float, float] = field(default_factory=dict)

    @property
    def average_best_overlap(self) -> float:
        """ABO -- mean best overlap over all ground-truth objects."""
        return float(self.best_overlaps.mean()) if self.best_overlaps.size else 0.0

    @property
    def mean_proposals(self) -> float:
        """Average number of proposals per image."""
        return float(np.mean(self.num_proposals)) if self.num_proposals else 0.0

    def to_dict(self) -> dict[str, object]:
        """JSON-friendly summary."""
        return {
            "num_objects": self.num_objects,
            "mean_proposals_per_image": self.mean_proposals,
            "average_best_overlap": self.average_best_overlap,
            "recall": {str(threshold): value for threshold, value in self.recall.items()},
        }


def best_overlaps(
    proposals_per_image: Sequence[np.ndarray],
    ground_truth_per_image: Sequence[np.ndarray],
    *,
    max_proposals: int | None = None,
) -> np.ndarray:
    """Best proposal IoU for every ground-truth object, pooled over images.

    Parameters
    ----------
    proposals_per_image : sequence of (M_i, 4) arrays
        In ranked order (Phase 6).
    ground_truth_per_image : sequence of (G_i, 4) arrays
        Aligned with ``proposals_per_image``.
    max_proposals : int or None
        Use only the first ``n`` proposals of each image; ``None`` uses all.

    Returns
    -------
    numpy.ndarray
        Shape ``(G,)``, float64.  An image with no proposals contributes zeros --
        its objects are simply not recalled.

    Complexity
    ----------
    ``O(sum_i M_i * G_i)``.
    """
    if len(proposals_per_image) != len(ground_truth_per_image):
        raise ValueError(
            f"{len(proposals_per_image)} proposal sets but "
            f"{len(ground_truth_per_image)} ground-truth sets"
        )
    collected: list[np.ndarray] = []
    for proposals, truth in zip(proposals_per_image, ground_truth_per_image):
        truth_array = np.asarray(truth)
        if truth_array.shape[0] == 0:
            continue
        proposal_array = np.asarray(proposals)
        if max_proposals is not None:
            proposal_array = proposal_array[:max_proposals]
        if proposal_array.shape[0] == 0:
            collected.append(np.zeros(truth_array.shape[0], dtype=np.float64))
            continue
        overlaps, _ = best_overlap(truth_array, proposal_array)
        collected.append(overlaps)
    if not collected:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(collected)


def recall_at_threshold(overlaps: np.ndarray, threshold: float) -> float:
    """Fraction of ground-truth objects whose best overlap reaches ``threshold``."""
    array = np.asarray(overlaps, dtype=np.float64)
    if array.size == 0:
        return 0.0
    return float(np.mean(array >= threshold))


def recall_vs_threshold(
    proposals_per_image: Sequence[np.ndarray],
    ground_truth_per_image: Sequence[np.ndarray],
    *,
    thresholds: Sequence[float] = DEFAULT_IOU_THRESHOLDS,
    max_proposals: int | None = None,
) -> ProposalRecallResult:
    """Recall as a function of the IoU threshold.

    Returns
    -------
    ProposalRecallResult
        With ``recall`` keyed by threshold and the ABO available.
    """
    overlaps = best_overlaps(
        proposals_per_image, ground_truth_per_image, max_proposals=max_proposals
    )
    return ProposalRecallResult(
        best_overlaps=overlaps,
        num_objects=int(overlaps.size),
        num_proposals=[int(np.asarray(p).shape[0]) for p in proposals_per_image],
        recall={
            float(threshold): recall_at_threshold(overlaps, float(threshold))
            for threshold in thresholds
        },
    )


def recall_vs_proposal_count(
    proposals_per_image: Sequence[np.ndarray],
    ground_truth_per_image: Sequence[np.ndarray],
    *,
    counts: Sequence[int] = DEFAULT_PROPOSAL_COUNTS,
    threshold: float = 0.5,
) -> dict[int, float]:
    """Recall at a fixed IoU as a function of the proposal budget.

    Uses the **first** ``n`` proposals of each image, i.e. the Phase 6 ranking --
    which is what makes the ranking worth having.

    Returns
    -------
    dict[int, float]
        Budget -> recall.
    """
    return {
        int(count): recall_at_threshold(
            best_overlaps(proposals_per_image, ground_truth_per_image, max_proposals=int(count)),
            threshold,
        )
        for count in counts
    }
