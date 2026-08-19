"""Tests for Phase 6 proposal generation, ranking and combination.

The hierarchies are built with a size-only similarity so the merge order -- and
therefore the hierarchy positions -- can be derived by hand.
"""

from __future__ import annotations

import numpy as np
import pytest

from selective_search.hierarchical_grouping import GroupingResult, group_regions
from selective_search.proposals import (
    DiversificationSetting,
    Proposal,
    ProposalSet,
    combine_proposal_sets,
    diversification_grid,
    generate_proposals,
    proposals_from_hierarchy,
    rank_proposals,
)
from selective_search.region import BBox, Region
from selective_search.similarity import SimilarityStrategy

SIZE_ONLY = SimilarityStrategy(color=False, texture=False, size=True, fill=False)


def _region(region_id: int, size: int, box: tuple[int, int, int, int]) -> Region:
    return Region(id=region_id, size=size, bbox=BBox(*box))


def _chain_hierarchy() -> GroupingResult:
    """A(4) -- B(1) -- C(2): B+C merge first (id 3), then A+BC (id 4, the root)."""
    regions = {
        0: _region(0, 4, (0, 0, 2, 2)),
        1: _region(1, 1, (2, 0, 3, 1)),
        2: _region(2, 2, (3, 0, 5, 1)),
    }
    adjacency = {0: {1}, 1: {0, 2}, 2: {1}}
    return group_regions(regions, adjacency, image_area=100, strategy=SIZE_ONLY)


def _proposal(box: tuple[int, int, int, int], strategy: str = "s", position: int = 1) -> Proposal:
    return Proposal(
        bbox=BBox(*box),
        priority=float(position),
        hierarchy_position=position,
        region_id=0,
        strategy_id=strategy,
        is_initial_region=False,
    )


# ----------------------------------------------------------------------
# One hierarchy -> proposals
# ----------------------------------------------------------------------


def test_every_hierarchy_region_becomes_a_proposal() -> None:
    result = _chain_hierarchy()
    proposals = proposals_from_hierarchy(result, "chain")

    assert len(proposals) == result.num_generated_regions == 5  # 2*3 - 1
    assert sorted(proposals.region_ids.tolist()) == [0, 1, 2, 3, 4]


def test_exact_boxes_and_positions() -> None:
    result = _chain_hierarchy()
    proposals = proposals_from_hierarchy(result, "chain")

    by_region = {proposal.region_id: proposal for proposal in proposals}
    # Merged regions come first, in creation order: 3 (B u C), then 4 (root).
    assert [p.region_id for p in proposals] == [3, 4, 0, 1, 2]
    assert by_region[3].bbox.as_tuple() == (2, 0, 5, 1)
    assert by_region[4].bbox.as_tuple() == (0, 0, 5, 2)
    assert by_region[0].bbox.as_tuple() == (0, 0, 2, 2)

    # i = 1 for the last merge (the root), 2 for the first merge, 3 for initials.
    assert by_region[4].hierarchy_position == 1
    assert by_region[3].hierarchy_position == 2
    assert {by_region[i].hierarchy_position for i in (0, 1, 2)} == {3}


def test_root_is_included_and_ranks_best_before_randomisation() -> None:
    result = _chain_hierarchy()
    proposals = proposals_from_hierarchy(result, "chain")

    root_proposals = [p for p in proposals if p.region_id == result.root_id]
    assert len(root_proposals) == 1
    root = root_proposals[0]
    assert root.hierarchy_position == 1
    assert root.priority == min(p.priority for p in proposals)
    assert root.bbox.as_tuple() == result.root.bbox.as_tuple()
    assert not root.is_initial_region


def test_initial_regions_are_included_with_the_worst_position() -> None:
    result = _chain_hierarchy()
    proposals = proposals_from_hierarchy(result, "chain")

    initial = [p for p in proposals if p.is_initial_region]
    assert {p.region_id for p in initial} == set(result.initial_region_ids)
    assert all(p.hierarchy_position == result.num_merges + 1 for p in initial)
    assert max(p.priority for p in proposals) == initial[0].priority


def test_single_region_hierarchy_yields_exactly_one_proposal() -> None:
    regions = {5: _region(5, 9, (0, 0, 3, 3))}
    result = group_regions(regions, {5: set()}, image_area=9, strategy=SIZE_ONLY)
    proposals = proposals_from_hierarchy(result, "single")

    assert len(proposals) == 1
    assert proposals[0].is_initial_region
    assert proposals[0].hierarchy_position == 1  # num_merges (0) + 1
    assert proposals.boxes.tolist() == [[0, 0, 3, 3]]


def test_boxes_come_from_region_bbox_unchanged() -> None:
    result = _chain_hierarchy()
    proposals = proposals_from_hierarchy(result, "chain")
    for proposal in proposals:
        assert proposal.bbox is result.all_regions[proposal.region_id].bbox


def test_empty_strategy_id_rejected() -> None:
    with pytest.raises(ValueError):
        proposals_from_hierarchy(_chain_hierarchy(), "")


# ----------------------------------------------------------------------
# Ranking
# ----------------------------------------------------------------------


def test_ranking_is_ascending_and_seeded() -> None:
    result = _chain_hierarchy()
    proposals = proposals_from_hierarchy(result, "chain")

    ranked = rank_proposals(proposals, seed=0)
    values = ranked.priorities
    assert np.all(np.diff(values) >= 0)  # ascending: lower is better
    assert len(ranked) == len(proposals)
    # hierarchy_position survives the ranking, only priority changes.
    assert sorted(ranked.hierarchy_positions.tolist()) == sorted(
        proposals.hierarchy_positions.tolist()
    )


def test_ranking_matches_the_paper_formula() -> None:
    """v = RND * i, with the RND draws taken in the pre-ranking order."""
    result = _chain_hierarchy()
    proposals = proposals_from_hierarchy(result, "chain")

    expected_values = np.random.default_rng(7).random(len(proposals)) * (
        proposals.hierarchy_positions.astype(np.float64)
    )
    ranked = rank_proposals(proposals, seed=7)
    assert np.allclose(np.sort(expected_values), ranked.priorities)

    order = np.argsort(expected_values, kind="stable")
    assert [p.region_id for p in ranked] == [proposals[i].region_id for i in order.tolist()]


def test_ranking_is_deterministic_for_a_seed_and_varies_across_seeds() -> None:
    proposals = proposals_from_hierarchy(_chain_hierarchy(), "chain")

    first = rank_proposals(proposals, seed=3)
    second = rank_proposals(proposals, seed=3)
    assert [p.region_id for p in first] == [p.region_id for p in second]
    assert np.array_equal(first.priorities, second.priorities)

    other = rank_proposals(proposals, seed=4)
    assert not np.array_equal(first.priorities, other.priorities)


def test_ranking_empty_set() -> None:
    assert len(rank_proposals(ProposalSet([]), seed=0)) == 0


# ----------------------------------------------------------------------
# Combination across strategies
# ----------------------------------------------------------------------


def test_combination_preserves_order_and_provenance() -> None:
    first = ProposalSet([_proposal((0, 0, 2, 2), "a"), _proposal((1, 1, 3, 3), "a")])
    second = ProposalSet([_proposal((4, 4, 6, 6), "b")])

    combined = combine_proposal_sets([first, second])
    assert len(combined) == 3
    assert combined.strategy_ids == ("a", "a", "b")
    assert combined.boxes.tolist() == [[0, 0, 2, 2], [1, 1, 3, 3], [4, 4, 6, 6]]


def test_combination_rejects_duplicate_strategy_ids() -> None:
    first = ProposalSet([_proposal((0, 0, 2, 2), "same")])
    second = ProposalSet([_proposal((4, 4, 6, 6), "same")])
    with pytest.raises(ValueError, match="more than one proposal set"):
        combine_proposal_sets([first, second])


def test_combination_of_nothing_is_empty() -> None:
    assert len(combine_proposal_sets([])) == 0


# ----------------------------------------------------------------------
# Full pipeline
# ----------------------------------------------------------------------


def test_generate_proposals_single_hierarchy() -> None:
    result = _chain_hierarchy()
    proposals = generate_proposals({"chain": result}, seed=0)

    assert len(proposals) == 5  # all distinct boxes, nothing removed
    assert np.all(np.diff(proposals.priorities) >= 0)
    assert proposals.boxes.shape == (5, 4)
    assert proposals.boxes.dtype == np.int32


def test_generate_proposals_removes_exact_duplicates_keeping_the_best_rank() -> None:
    """Two strategies over identical geometry produce identical boxes."""
    result = _chain_hierarchy()
    hierarchies = {"a": result, "b": result}

    with_duplicates = generate_proposals(hierarchies, seed=0, remove_duplicates=False)
    deduplicated = generate_proposals(hierarchies, seed=0, remove_duplicates=True)

    assert len(with_duplicates) == 10
    assert len(deduplicated) == 5
    # Deduplication keeps the first (best-ranked) copy of each box.
    boxes = [tuple(box) for box in with_duplicates.boxes.tolist()]
    expected_first = []
    seen = set()
    for index, box in enumerate(boxes):
        if box not in seen:
            seen.add(box)
            expected_first.append(index)
    assert deduplicated.boxes.tolist() == with_duplicates.boxes[expected_first].tolist()
    assert np.all(np.diff(deduplicated.priorities) >= 0)


def test_duplicate_survivor_keeps_its_own_provenance() -> None:
    result = _chain_hierarchy()
    proposals = generate_proposals({"a": result, "b": result}, seed=1)
    # Every surviving proposal still knows which strategy produced it.
    assert set(proposals.strategy_ids) <= {"a", "b"}
    assert len(set(proposals.strategy_ids)) >= 1


def test_generate_proposals_is_deterministic() -> None:
    result = _chain_hierarchy()
    runs = [generate_proposals({"a": result, "b": result}, seed=5) for _ in range(3)]
    reference = runs[0]
    for run in runs[1:]:
        assert run.boxes.tolist() == reference.boxes.tolist()
        assert np.array_equal(run.priorities, reference.priorities)
        assert run.strategy_ids == reference.strategy_ids


def test_minimum_size_filter() -> None:
    result = _chain_hierarchy()
    unfiltered = generate_proposals({"chain": result}, seed=0, min_box_size=0)
    filtered = generate_proposals({"chain": result}, seed=0, min_box_size=2)

    assert len(unfiltered) == 5
    # Only boxes at least 2x2 survive: the root (5x2) and region 0 (2x2).
    assert filtered.boxes.tolist() != unfiltered.boxes.tolist()
    for box in filtered.boxes.tolist():
        assert box[2] - box[0] >= 2 and box[3] - box[1] >= 2
    assert len(filtered) == 2


def test_generate_proposals_of_nothing() -> None:
    proposals = generate_proposals({}, seed=0)
    assert len(proposals) == 0
    assert proposals.boxes.shape == (0, 4)
    assert proposals.priorities.shape == (0,)


def test_negative_min_box_size_rejected() -> None:
    with pytest.raises(ValueError):
        generate_proposals({"a": _chain_hierarchy()}, min_box_size=-1)


# ----------------------------------------------------------------------
# ProposalSet views
# ----------------------------------------------------------------------


def test_proposal_set_array_views() -> None:
    result = _chain_hierarchy()
    proposals = proposals_from_hierarchy(result, "chain")

    assert proposals.boxes.shape == (5, 4)
    assert proposals.priorities.shape == (5,)
    assert proposals.region_ids.shape == (5,)
    assert proposals.hierarchy_positions.shape == (5,)
    assert proposals.strategy_ids == ("chain",) * 5
    assert isinstance(proposals.strategy_ids, tuple)


def test_top_k_and_select() -> None:
    result = _chain_hierarchy()
    ranked = generate_proposals({"chain": result}, seed=0)

    top = ranked.top_k(2)
    assert len(top) == 2
    assert top.boxes.tolist() == ranked.boxes[:2].tolist()
    assert len(ranked.top_k(0)) == 0
    assert len(ranked.top_k(99)) == len(ranked)
    with pytest.raises(ValueError):
        ranked.top_k(-1)

    selected = ranked.select([2, 0])
    assert selected.boxes.tolist() == [ranked.boxes[2].tolist(), ranked.boxes[0].tolist()]


def test_describe_mentions_the_counts() -> None:
    proposals = proposals_from_hierarchy(_chain_hierarchy(), "chain")
    text = proposals.describe()
    assert "proposals        : 5" in text
    assert "initial regions: 3" in text
    assert ProposalSet([]).describe() == "proposals: 0"


# ----------------------------------------------------------------------
# Diversification interface (typed only; the sweep is not run here)
# ----------------------------------------------------------------------


def test_diversification_grid_sizes_match_the_paper() -> None:
    """IJCV 2013 Table 4: Fast = 8 variants, Quality = 80."""
    colour_texture_size_fill = SimilarityStrategy(True, True, True, True)
    texture_size_fill = SimilarityStrategy(False, True, True, True)
    fill_only = SimilarityStrategy(False, False, False, True)
    size_only = SimilarityStrategy(False, False, True, False)

    fast = diversification_grid(
        ["hsv", "lab"], [50.0, 100.0], [colour_texture_size_fill, texture_size_fill]
    )
    quality = diversification_grid(
        ["hsv", "lab", "rgi", "hue", "intensity"],
        [50.0, 100.0, 150.0, 300.0],
        [colour_texture_size_fill, texture_size_fill, fill_only, size_only],
    )

    assert len(fast) == 8
    assert len(quality) == 80
    assert len({setting.identifier for setting in quality}) == 80


def test_diversification_setting_identifier() -> None:
    setting = DiversificationSetting(
        color_space="hsv", k=50.0, strategy=SimilarityStrategy(True, True, True, True)
    )
    assert setting.identifier == "hsv_k50_C+T+S+F"


# ----------------------------------------------------------------------
# End to end
# ----------------------------------------------------------------------


def test_end_to_end_from_an_image() -> None:
    from segmentation.felzenszwalb import segment_image
    from selective_search.adjacency import build_adjacency
    from selective_search.color_hist import attach_color_histograms
    from selective_search.color_space import convert_color_space
    from selective_search.region import build_regions
    from selective_search.similarity import IJCV2013_ALL
    from selective_search.texture_hist import attach_texture_histograms

    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, size=(24, 32, 3)).astype(np.uint8)
    label_map = segment_image(image, k=100.0, min_size=10).label_map
    color_image = convert_color_space(image, "hsv")

    regions = build_regions(label_map)
    attach_color_histograms(regions, color_image, label_map)
    attach_texture_histograms(regions, color_image, label_map)
    adjacency = build_adjacency(label_map)
    hierarchy = group_regions(regions, adjacency, int(label_map.size), IJCV2013_ALL)

    proposals = generate_proposals({"hsv_k100": hierarchy}, seed=0)

    assert len(proposals) <= 2 * len(regions) - 1
    boxes = proposals.boxes
    height, width = label_map.shape
    assert np.all(boxes[:, 0] >= 0) and np.all(boxes[:, 1] >= 0)
    assert np.all(boxes[:, 2] <= width) and np.all(boxes[:, 3] <= height)
    # The whole-image box is among the proposals.
    assert [0, 0, width, height] in boxes.tolist()
