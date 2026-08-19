"""Tests for VOC AP, detection matching and proposal recall.

Every expectation is derived by hand from the official rules:

* VOC 2007 devkit, Section 4.4: IoU with a ground-truth box must exceed 50%;
  "Multiple detections of the same object in an image are considered false
  detections"; "Objects marked as 'difficult' [...] are currently ignored".
* Everingham et al., IJCV 2010, Section 4.2: the 11-point interpolated AP,
  ``AP = (1/11) sum_{r in {0,0.1,...,1}} max_{r~>=r} p(r~)``.
"""

from __future__ import annotations

import numpy as np
import pytest

from evaluation.detection_eval import (
    ImageDetections,
    ImageGroundTruth,
    evaluate_class,
    evaluate_detections,
)
from evaluation.proposal_recall import (
    best_overlaps,
    recall_at_threshold,
    recall_vs_proposal_count,
    recall_vs_threshold,
)
from evaluation.voc_ap import AP_MODES, VOC_IOU_THRESHOLD, average_precision, precision_recall_curve


def _box(x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    return np.array([x1, y1, x2, y2], dtype=np.int32)


# ----------------------------------------------------------------------
# The AP definitions
# ----------------------------------------------------------------------


def test_protocol_constants() -> None:
    assert VOC_IOU_THRESHOLD == 0.5
    assert AP_MODES == ("voc2007", "area")


def test_eleven_point_ap_of_a_perfect_curve_is_one() -> None:
    precision = np.array([1.0, 1.0, 1.0])
    recall = np.array([1 / 3, 2 / 3, 1.0])
    assert average_precision(precision, recall, mode="voc2007") == pytest.approx(1.0)
    assert average_precision(precision, recall, mode="area") == pytest.approx(1.0)


def test_eleven_point_ap_hand_calculated() -> None:
    """One TP then one FP, with a single ground-truth object.

    precision = [1.0, 0.5], recall = [1.0, 1.0].
    p_interp(r) = 1.0 for every r in {0, 0.1, ..., 1.0} (recall reaches 1.0 with
    precision 1.0), so AP = 11 * 1.0 / 11 = 1.0.
    """
    precision, recall = precision_recall_curve(np.array([1, 0]), np.array([0, 1]), 1)
    assert precision.tolist() == [1.0, 0.5]
    assert recall.tolist() == [1.0, 1.0]
    assert average_precision(precision, recall, "voc2007") == pytest.approx(1.0)


def test_eleven_point_ap_with_partial_recall() -> None:
    """Two objects, one found: recall tops out at 0.5 with precision 1.0.

    p_interp(r) = 1.0 for r in {0, ..., 0.5} (6 levels) and 0 above, so
    AP = 6/11.
    """
    precision, recall = precision_recall_curve(np.array([1]), np.array([0]), 2)
    assert recall.tolist() == [0.5]
    assert average_precision(precision, recall, "voc2007") == pytest.approx(6 / 11)
    # The area definition gives a different number for the same curve.
    assert average_precision(precision, recall, "area") == pytest.approx(0.5)


def test_the_two_ap_modes_are_not_interchangeable() -> None:
    precision = np.array([1.0, 0.5, 0.67])
    recall = np.array([0.25, 0.25, 0.5])
    voc2007 = average_precision(precision, recall, "voc2007")
    area = average_precision(precision, recall, "area")
    assert voc2007 != pytest.approx(area)


def test_ap_of_nothing_is_zero_and_bad_mode_rejected() -> None:
    assert average_precision(np.zeros(0), np.zeros(0)) == 0.0
    with pytest.raises(ValueError):
        average_precision(np.array([1.0]), np.array([1.0]), mode="coco")


# ----------------------------------------------------------------------
# Detection matching
# ----------------------------------------------------------------------


def test_one_gt_one_correct_detection_gives_ap_one() -> None:
    truth = [ImageGroundTruth("a", _box(0, 0, 10, 10)[None, :], np.array([False]))]
    detections = [ImageDetections("a", _box(0, 0, 10, 10)[None, :], np.array([0.9]))]

    result = evaluate_class(detections, truth, "cat")
    assert result.num_positives == 1
    assert result.average_precision == pytest.approx(1.0)


def test_duplicate_detections_are_false_positives() -> None:
    """Devkit: 5 detections of one object = 1 correct and 4 false detections."""
    truth = [ImageGroundTruth("a", _box(0, 0, 10, 10)[None, :], np.array([False]))]
    boxes = np.stack([_box(0, 0, 10, 10)] * 5)
    detections = [ImageDetections("a", boxes, np.array([0.9, 0.8, 0.7, 0.6, 0.5]))]

    result = evaluate_class(detections, truth, "cat")
    assert result.num_detections == 5
    # Highest-scoring detection claims the object; the rest are false positives.
    assert result.precision[0] == pytest.approx(1.0)
    assert result.precision[-1] == pytest.approx(0.2)
    assert result.recall[-1] == pytest.approx(1.0)


def test_detection_below_the_iou_threshold_is_a_false_positive() -> None:
    truth = [ImageGroundTruth("a", _box(0, 0, 10, 10)[None, :], np.array([False]))]
    # IoU 0.3 -- below 0.5.
    detections = [ImageDetections("a", _box(0, 0, 30, 10)[None, :], np.array([0.9]))]

    result = evaluate_class(detections, truth, "cat")
    assert result.average_precision == pytest.approx(0.0)
    assert result.recall[-1] == pytest.approx(0.0)


def test_iou_threshold_boundary() -> None:
    """A detection at exactly 0.5 IoU counts (the devkit code tests `>=`)."""
    truth = [ImageGroundTruth("a", _box(0, 0, 10, 10)[None, :], np.array([False]))]
    detections = [ImageDetections("a", _box(0, 0, 20, 10)[None, :], np.array([0.9]))]
    from evaluation.iou import iou

    assert iou(_box(0, 0, 10, 10), _box(0, 0, 20, 10)[None, :])[0] == pytest.approx(0.5)
    assert evaluate_class(detections, truth, "cat").average_precision == pytest.approx(1.0)


def test_difficult_objects_are_ignored_not_penalised() -> None:
    """A detection on a difficult object is neither a TP nor an FP."""
    truth = [
        ImageGroundTruth(
            "a",
            np.stack([_box(0, 0, 10, 10), _box(50, 50, 60, 60)]),
            np.array([False, True]),  # the second object is difficult
        )
    ]
    detections = [
        ImageDetections(
            "a",
            np.stack([_box(50, 50, 60, 60), _box(0, 0, 10, 10)]),
            np.array([0.95, 0.9]),  # the difficult one scores highest
        )
    ]

    result = evaluate_class(detections, truth, "cat")
    assert result.num_positives == 1  # the difficult object does not count for recall
    assert result.num_detections == 1  # the difficult-matched detection was dropped
    assert result.average_precision == pytest.approx(1.0)


def test_detections_on_an_image_without_objects_are_false_positives() -> None:
    truth = [
        ImageGroundTruth("a", _box(0, 0, 10, 10)[None, :], np.array([False])),
        ImageGroundTruth("b", np.zeros((0, 4), dtype=np.int32), np.zeros(0, dtype=bool)),
    ]
    detections = [
        ImageDetections("a", _box(0, 0, 10, 10)[None, :], np.array([0.9])),
        ImageDetections("b", _box(0, 0, 10, 10)[None, :], np.array([0.95])),
    ]

    result = evaluate_class(detections, truth, "cat")
    assert result.num_detections == 2
    # The higher-scoring detection is the false positive on image b.
    assert result.precision[0] == pytest.approx(0.0)
    assert result.average_precision < 1.0


def test_multiple_images_and_objects() -> None:
    truth = [
        ImageGroundTruth("a", np.stack([_box(0, 0, 10, 10), _box(40, 0, 50, 10)]),
                         np.array([False, False])),
        ImageGroundTruth("b", _box(0, 0, 10, 10)[None, :], np.array([False])),
    ]
    detections = [
        ImageDetections("a", np.stack([_box(0, 0, 10, 10), _box(40, 0, 50, 10)]),
                        np.array([0.9, 0.8])),
        ImageDetections("b", _box(0, 0, 10, 10)[None, :], np.array([0.7])),
    ]
    result = evaluate_class(detections, truth, "cat")
    assert result.num_positives == 3
    assert result.average_precision == pytest.approx(1.0)


def test_equal_scores_are_ordered_deterministically() -> None:
    truth = [ImageGroundTruth("a", _box(0, 0, 10, 10)[None, :], np.array([False]))]
    detections = [
        ImageDetections("a", np.stack([_box(0, 0, 10, 10), _box(90, 90, 99, 99)]),
                        np.array([0.5, 0.5]))
    ]
    first = evaluate_class(detections, truth, "cat")
    second = evaluate_class(detections, truth, "cat")
    assert first.average_precision == second.average_precision
    assert np.array_equal(first.precision, second.precision)


def test_no_detections_gives_zero_ap() -> None:
    truth = [ImageGroundTruth("a", _box(0, 0, 10, 10)[None, :], np.array([False]))]
    result = evaluate_class([], truth, "cat")
    assert result.average_precision == 0.0
    assert result.num_detections == 0


# ----------------------------------------------------------------------
# mAP
# ----------------------------------------------------------------------


def test_map_is_the_unweighted_mean_over_classes() -> None:
    truth_cat = [ImageGroundTruth("a", _box(0, 0, 10, 10)[None, :], np.array([False]))]
    truth_dog = [
        ImageGroundTruth("a", np.stack([_box(0, 0, 10, 10), _box(40, 0, 50, 10)]),
                         np.array([False, False]))
    ]
    detections_cat = [ImageDetections("a", _box(0, 0, 10, 10)[None, :], np.array([0.9]))]
    detections_dog = [ImageDetections("a", _box(0, 0, 10, 10)[None, :], np.array([0.9]))]

    evaluation = evaluate_detections(
        {"cat": detections_cat, "dog": detections_dog},
        {"cat": truth_cat, "dog": truth_dog},
        class_names=["cat", "dog"],
    )
    cat_ap = evaluation.per_class["cat"].average_precision
    dog_ap = evaluation.per_class["dog"].average_precision
    assert cat_ap == pytest.approx(1.0)
    assert dog_ap == pytest.approx(6 / 11)  # one of two objects found
    # Unweighted: the two-object class does not count double.
    assert evaluation.mean_average_precision == pytest.approx((cat_ap + dog_ap) / 2)
    assert "mAP" in evaluation.describe()
    assert evaluation.to_dict()["mode"] == "voc2007"


def test_class_without_detections_still_has_an_ap() -> None:
    evaluation = evaluate_detections(
        {},
        {"cat": [ImageGroundTruth("a", _box(0, 0, 4, 4)[None, :], np.array([False]))]},
        class_names=["cat"],
    )
    assert evaluation.per_class["cat"].average_precision == 0.0
    assert evaluation.mean_average_precision == 0.0


# ----------------------------------------------------------------------
# Proposal recall
# ----------------------------------------------------------------------


def test_best_overlap_per_object() -> None:
    proposals = [np.stack([_box(0, 0, 10, 10), _box(40, 0, 50, 10)])]
    truth = [np.stack([_box(0, 0, 10, 10), _box(40, 0, 44, 10)])]
    overlaps = best_overlaps(proposals, truth)
    assert overlaps.shape == (2,)
    assert overlaps[0] == pytest.approx(1.0)
    assert overlaps[1] == pytest.approx(0.4)


def test_recall_vs_threshold_hand_calculated() -> None:
    proposals = [np.stack([_box(0, 0, 10, 10), _box(40, 0, 44, 10)])]
    truth = [np.stack([_box(0, 0, 10, 10), _box(40, 0, 50, 10)])]

    result = recall_vs_threshold(proposals, truth, thresholds=[0.3, 0.5, 0.9])
    assert result.num_objects == 2
    assert result.recall[0.3] == pytest.approx(1.0)   # 1.0 and 0.4 both >= 0.3
    assert result.recall[0.5] == pytest.approx(0.5)   # only the exact match
    assert result.recall[0.9] == pytest.approx(0.5)
    assert result.average_best_overlap == pytest.approx(0.7)


def test_recall_vs_proposal_count_uses_the_ranking() -> None:
    """Only the first n proposals count, so the ranking matters."""
    proposals = [np.stack([_box(90, 90, 99, 99), _box(0, 0, 10, 10)])]
    truth = [_box(0, 0, 10, 10)[None, :]]

    curve = recall_vs_proposal_count(proposals, truth, counts=[1, 2], threshold=0.5)
    assert curve[1] == pytest.approx(0.0)  # the matching box is ranked second
    assert curve[2] == pytest.approx(1.0)


def test_recall_edge_cases() -> None:
    assert recall_at_threshold(np.zeros(0), 0.5) == 0.0
    # An image with no proposals recalls nothing but does not crash.
    overlaps = best_overlaps([np.zeros((0, 4), dtype=np.int32)], [_box(0, 0, 4, 4)[None, :]])
    assert overlaps.tolist() == [0.0]
    with pytest.raises(ValueError):
        best_overlaps([np.zeros((0, 4), dtype=np.int32)], [])
