"""Tests for Phase 5, the greedy hierarchical grouping (IJCV 2013 Algorithm 1).

The hierarchies here are small enough to work out on paper.  Where a test needs a
specific merge order it uses a size-only strategy, because
``s_size = 1 - (|a| + |b|) / |im|`` is trivial to evaluate by hand and depends on
nothing but the two sizes.
"""

from __future__ import annotations

import numpy as np
import pytest

from selective_search.adjacency import validate_adjacency
from selective_search.hierarchical_grouping import (
    GroupingResult,
    MergeRecord,
    group_regions,
    merge_regions,
)
from selective_search.region import BBox, Region
from selective_search.similarity import (
    ICCV2011,
    IJCV2013_ALL,
    SimilarityStrategy,
)

SIZE_ONLY = SimilarityStrategy(color=False, texture=False, size=True, fill=False)
COLOR_ONLY = SimilarityStrategy(color=True, texture=False, size=False, fill=False)


def _region(
    region_id: int,
    size: int,
    box: tuple[int, int, int, int],
    color: np.ndarray | None = None,
    texture: np.ndarray | None = None,
) -> Region:
    return Region(id=region_id, size=size, bbox=BBox(*box), color_hist=color, texture_hist=texture)


def _row(sizes: list[int], start_id: int = 0) -> dict[int, Region]:
    """Lay regions out left to right, each a `size` x 1 strip, so size == bbox area."""
    regions: dict[int, Region] = {}
    offset = 0
    for index, size in enumerate(sizes):
        regions[start_id + index] = _region(start_id + index, size, (offset, 0, offset + size, 1))
        offset += size
    return regions


def _chain_adjacency(ids: list[int]) -> dict[int, set[int]]:
    """A -- B -- C -- ... over the given ids, in order."""
    adjacency: dict[int, set[int]] = {region_id: set() for region_id in ids}
    for left, right in zip(ids, ids[1:]):
        adjacency[left].add(right)
        adjacency[right].add(left)
    return adjacency


def _hist(*values: float) -> np.ndarray:
    histogram = np.array(values, dtype=np.float32)
    return histogram / histogram.sum()


def _chain() -> tuple[dict[int, Region], dict[int, set[int]]]:
    """A -- B -- C, with sizes chosen so that B+C is the most similar pair.

    Sizes 4, 1, 2 over an image of 100 pixels give
    ``s_size(A,B) = 1 - 5/100 = 0.95`` and ``s_size(B,C) = 1 - 3/100 = 0.97``,
    so B and C merge first.
    """
    regions = {
        0: _region(0, 4, (0, 0, 2, 2)),
        1: _region(1, 1, (2, 0, 3, 1)),
        2: _region(2, 2, (3, 0, 5, 1)),
    }
    adjacency = {0: {1}, 1: {0, 2}, 2: {1}}
    return regions, adjacency


# ----------------------------------------------------------------------
# merge_regions
# ----------------------------------------------------------------------


def test_merge_regions_geometry_and_descriptors() -> None:
    a = _region(0, 3, (0, 0, 3, 1), _hist(1.0, 0.0), _hist(1.0, 0.0, 0.0, 0.0))
    b = _region(1, 1, (3, 0, 4, 2), _hist(0.0, 1.0), _hist(0.0, 0.0, 0.0, 1.0))

    merged = merge_regions(a, b, new_id=7)

    assert merged.id == 7
    assert merged.size == 4
    assert merged.bbox.as_tuple() == (0, 0, 4, 2)
    assert merged.color_hist is not None and merged.texture_hist is not None
    assert a.color_hist is not None
    # eq. (2): (3 * [1,0] + 1 * [0,1]) / 4
    assert np.allclose(merged.color_hist, [0.75, 0.25])
    assert np.allclose(merged.texture_hist, [0.75, 0.0, 0.0, 0.25])
    # The children are untouched, so the hierarchy stays inspectable.
    assert a.size == 3 and np.allclose(a.color_hist, [1.0, 0.0])
    assert b.size == 1 and b.bbox.as_tuple() == (3, 0, 4, 2)


def test_merge_regions_without_descriptors() -> None:
    merged = merge_regions(_region(0, 2, (0, 0, 2, 1)), _region(1, 3, (2, 0, 5, 1)), 5)
    assert merged.size == 5
    assert merged.color_hist is None
    assert merged.texture_hist is None


def test_merge_regions_rejects_half_missing_descriptors_and_self_merge() -> None:
    a = _region(0, 2, (0, 0, 2, 1), _hist(1.0, 1.0))
    b = _region(1, 2, (2, 0, 4, 1))
    with pytest.raises(ValueError, match="one region has it"):
        merge_regions(a, b, 5)
    with pytest.raises(ValueError, match="itself"):
        merge_regions(a, a, 5)


# ----------------------------------------------------------------------
# A hand-derived hierarchy: A -- B -- C
# ----------------------------------------------------------------------


def test_chain_hierarchy_exact_merge_history() -> None:
    regions, adjacency = _chain()
    result = group_regions(regions, adjacency, image_area=100, strategy=SIZE_ONLY)

    assert [
        (m.left_id, m.right_id, m.new_id, m.active_count_after) for m in result.merge_history
    ] == [(1, 2, 3, 2), (0, 3, 4, 1)]
    # s_size(B,C) = 1 - 3/100, then s_size(A, BuC) = 1 - 7/100.
    assert result.merge_history[0].similarity == pytest.approx(0.97)
    assert result.merge_history[1].similarity == pytest.approx(0.93)
    assert isinstance(result.merge_history[0], MergeRecord)
    assert result.root_id == 4
    assert result.initial_region_ids == (0, 1, 2)


def test_chain_hierarchy_new_regions() -> None:
    regions, adjacency = _chain()
    result = group_regions(regions, adjacency, image_area=100, strategy=SIZE_ONLY)

    first = result.all_regions[3]  # B u C
    assert first.size == 3
    assert first.bbox.as_tuple() == (2, 0, 5, 1)

    root = result.root
    assert root.size == 7
    assert root.bbox.as_tuple() == (0, 0, 5, 2)
    assert result.children_of(4) == (0, 3)
    assert result.children_of(0) is None


def test_chain_hierarchy_parent_map() -> None:
    regions, adjacency = _chain()
    result = group_regions(regions, adjacency, image_area=100, strategy=SIZE_ONLY)

    # Mirrors the reference implementation's `hierarchy` array.
    assert result.parent == {1: 3, 2: 3, 0: 4, 3: 4}
    assert result.root_id not in result.parent


def test_first_merge_follows_the_descriptors_not_the_ids() -> None:
    """With a colour-only strategy the most similar histograms merge first."""
    regions = {
        0: _region(0, 4, (0, 0, 2, 2), _hist(1.0, 0.0, 0.0)),
        1: _region(1, 4, (2, 0, 4, 2), _hist(0.0, 1.0, 0.0)),
        2: _region(2, 4, (4, 0, 6, 2), _hist(0.0, 0.9, 0.1)),
    }
    adjacency = {0: {1}, 1: {0, 2}, 2: {1}}

    result = group_regions(regions, adjacency, image_area=100, strategy=COLOR_ONLY)
    first = result.merge_history[0]
    assert (first.left_id, first.right_id) == (1, 2)
    assert first.similarity == pytest.approx(0.9)


# ----------------------------------------------------------------------
# Adjacency updates
# ----------------------------------------------------------------------


def test_adjacency_update_on_a_diamond() -> None:
    """A -- B -- C, A -- D -- C: merging B and C rewires both survivors.

            B
           / \\
          A   C
           \\ /
            D
    """
    regions = {
        0: _region(0, 10, (0, 0, 5, 2)),  # A
        1: _region(1, 1, (5, 0, 6, 1)),  # B
        2: _region(2, 2, (6, 0, 8, 1)),  # C
        3: _region(3, 10, (0, 2, 5, 4)),  # D
    }
    adjacency = {0: {1, 3}, 1: {0, 2}, 2: {1, 3}, 3: {0, 2}}

    merges: list[MergeRecord] = []
    result = group_regions(
        regions, adjacency, image_area=1000, strategy=SIZE_ONLY, on_merge=merges.append
    )

    # B (1) and C (2) are the smallest pair, so they merge first into region 4.
    first = result.merge_history[0]
    assert (first.left_id, first.right_id, first.new_id) == (1, 2, 4)
    assert merges == result.merge_history  # the callback saw exactly the same records

    # Rebuild the adjacency state right after the first merge and check it.
    working = {0: {1, 3}, 1: {0, 2}, 2: {1, 3}, 3: {0, 2}}
    neighbours = (working.pop(1) | working.pop(2)) - {1, 2}
    for neighbour in neighbours:
        working[neighbour].discard(1)
        working[neighbour].discard(2)
        working[neighbour].add(4)
    working[4] = neighbours
    assert working == {0: {3, 4}, 3: {0, 4}, 4: {0, 3}}
    validate_adjacency(working)
    assert 4 not in working[4]  # no self-loop
    assert all(1 not in n and 2 not in n for n in working.values())  # no stale references


def test_adjacency_invariants_hold_after_every_merge() -> None:
    """Re-run the algorithm step by step and validate the graph each time."""
    regions = _row([1, 2, 3, 4, 5, 6])
    adjacency = _chain_adjacency(list(range(6)))
    result = group_regions(regions, adjacency, image_area=1000, strategy=SIZE_ONLY)

    working = {region_id: set(neighbours) for region_id, neighbours in adjacency.items()}
    active = set(regions)
    for record in result.merge_history:
        assert record.left_id in active and record.right_id in active
        neighbours = (working.pop(record.left_id) | working.pop(record.right_id)) - {
            record.left_id,
            record.right_id,
        }
        for neighbour in neighbours:
            working[neighbour].discard(record.left_id)
            working[neighbour].discard(record.right_id)
            working[neighbour].add(record.new_id)
        working[record.new_id] = neighbours
        active -= {record.left_id, record.right_id}
        active.add(record.new_id)

        validate_adjacency(working)  # symmetry, no self-loops, closure
        assert set(working) == active  # every active region has an entry, no more
        assert len(active) == record.active_count_after
    assert len(active) == 1


# ----------------------------------------------------------------------
# Stale heap entries (mandatory)
# ----------------------------------------------------------------------


def test_stale_heap_entry_is_skipped() -> None:
    """A pair queued before one of its regions was merged must never be applied.

    A(1) -- B(1) -- C(1), all sizes 1: with a size-only strategy every initial
    pair scores identically, so both (0,1) and (1,2) sit in the heap.  The
    tie-break picks (0,1) first, which makes the queued (1,2) entry stale --
    region 1 no longer exists.  If it were applied, the history would contain a
    merge of an inactive region.
    """
    regions = {
        0: _region(0, 1, (0, 0, 1, 1)),
        1: _region(1, 1, (1, 0, 2, 1)),
        2: _region(2, 1, (2, 0, 3, 1)),
    }
    adjacency = {0: {1}, 1: {0, 2}, 2: {1}}

    result = group_regions(regions, adjacency, image_area=100, strategy=SIZE_ONLY)

    assert [(m.left_id, m.right_id, m.new_id) for m in result.merge_history] == [
        (0, 1, 3),
        (2, 3, 4),
    ]
    # The stale (1, 2) entry never produced a merge involving the dead region 1.
    merged_ids = {record.left_id for record in result.merge_history} | {
        record.right_id for record in result.merge_history
    }
    assert merged_ids == {0, 1, 2, 3}
    # No region is ever consumed twice.
    consumed = [record.left_id for record in result.merge_history] + [
        record.right_id for record in result.merge_history
    ]
    assert len(consumed) == len(set(consumed))


def test_every_region_is_consumed_at_most_once_on_a_dense_graph() -> None:
    """A graph with many equal similarities maximises the number of stale entries."""
    regions = {i: _region(i, 1, (i, 0, i + 1, 1)) for i in range(8)}
    adjacency = {i: {j for j in range(8) if j != i} for i in range(8)}  # complete graph

    result = group_regions(regions, adjacency, image_area=1000, strategy=SIZE_ONLY)

    consumed = [record.left_id for record in result.merge_history] + [
        record.right_id for record in result.merge_history
    ]
    assert len(consumed) == len(set(consumed)) == 14  # 2 * (8 - 1)
    assert result.num_merges == 7
    assert result.num_generated_regions == 15


# ----------------------------------------------------------------------
# Tie-breaking and determinism
# ----------------------------------------------------------------------


def test_ties_are_broken_by_the_lowest_canonical_pair() -> None:
    """Four equal-size regions in a ring: every initial pair ties at the same value."""
    regions = {i: _region(i, 1, (i, 0, i + 1, 1)) for i in range(4)}
    adjacency = {0: {1, 3}, 1: {0, 2}, 2: {1, 3}, 3: {0, 2}}

    result = group_regions(regions, adjacency, image_area=100, strategy=SIZE_ONLY)

    # All four initial pairs score 1 - 2/100; the documented rule takes the
    # lexicographically smallest canonical pair, (0, 1).
    first = result.merge_history[0]
    assert (first.left_id, first.right_id) == (0, 1)
    assert first.similarity == pytest.approx(0.98)


def test_repeated_runs_produce_identical_histories() -> None:
    rng = np.random.default_rng(0)
    regions = _row([int(rng.integers(1, 20)) for _ in range(12)])
    for region in regions.values():
        color = rng.random(10).astype(np.float32)
        texture = rng.random(80).astype(np.float32)
        region.color_hist = color / color.sum()
        region.texture_hist = texture / texture.sum()
    adjacency = _chain_adjacency(list(range(12)))
    adjacency[0].add(6)
    adjacency[6].add(0)

    histories = []
    for _ in range(5):
        result = group_regions(
            dict(regions), {k: set(v) for k, v in adjacency.items()}, 400, IJCV2013_ALL
        )
        histories.append(
            [
                (m.left_id, m.right_id, m.new_id, round(m.similarity, 12))
                for m in result.merge_history
            ]
        )
    assert all(history == histories[0] for history in histories)


def test_result_does_not_depend_on_dict_or_set_insertion_order() -> None:
    """Shuffling the containers must not change the hierarchy."""
    regions, adjacency = _chain()
    forward = group_regions(regions, adjacency, 100, SIZE_ONLY)

    shuffled_regions = {rid: regions[rid] for rid in reversed(sorted(regions))}
    shuffled_adjacency = {
        rid: set(reversed(sorted(adjacency[rid]))) for rid in reversed(sorted(adjacency))
    }
    backward = group_regions(shuffled_regions, shuffled_adjacency, 100, SIZE_ONLY)

    assert forward.merge_history == backward.merge_history


# ----------------------------------------------------------------------
# Hierarchy counts
# ----------------------------------------------------------------------


@pytest.mark.parametrize("num_regions", [1, 2, 3, 5, 10])
def test_hierarchy_counts(num_regions: int) -> None:
    regions = _row([i + 1 for i in range(num_regions)])
    adjacency = _chain_adjacency(list(range(num_regions)))

    result = group_regions(regions, adjacency, image_area=1000, strategy=SIZE_ONLY)

    assert result.num_initial_regions == num_regions
    assert result.num_merges == num_regions - 1
    assert result.num_generated_regions == 2 * num_regions - 1
    assert result.root_id in result.all_regions
    assert len(result.parent) == 2 * num_regions - 2  # everything except the root
    # Active count decreases by exactly one per merge.
    expected_active = list(range(num_regions - 1, 0, -1))
    assert [record.active_count_after for record in result.merge_history] == expected_active


def test_root_covers_every_pixel_of_the_initial_regions() -> None:
    regions = _row([1, 2, 3, 4, 5, 6])
    adjacency = _chain_adjacency(list(range(6)))

    result = group_regions(regions, adjacency, image_area=1000, strategy=SIZE_ONLY)

    assert result.root.size == sum(region.size for region in regions.values()) == 21
    assert result.root.bbox.as_tuple() == (0, 0, 21, 1)


def test_new_ids_continue_past_non_contiguous_initial_ids() -> None:
    """Initial ids {2, 7, 9} are kept; new regions start at 10."""
    regions = {
        2: _region(2, 1, (0, 0, 1, 1)),
        7: _region(7, 2, (1, 0, 3, 1)),
        9: _region(9, 3, (3, 0, 6, 1)),
    }
    adjacency = {2: {7}, 7: {2, 9}, 9: {7}}

    result = group_regions(regions, adjacency, image_area=100, strategy=SIZE_ONLY)

    assert result.initial_region_ids == (2, 7, 9)
    assert [record.new_id for record in result.merge_history] == [10, 11]
    assert set(result.all_regions) == {2, 7, 9, 10, 11}
    assert result.root_id == 11


# ----------------------------------------------------------------------
# Edge cases
# ----------------------------------------------------------------------


def test_single_region_produces_no_merges() -> None:
    regions = {5: _region(5, 9, (0, 0, 3, 3))}
    result = group_regions(regions, {5: set()}, image_area=9, strategy=SIZE_ONLY)

    assert result.num_merges == 0
    assert result.num_generated_regions == 1
    assert result.root_id == 5
    assert result.parent == {}


def test_two_adjacent_regions_merge_exactly_once() -> None:
    regions = {0: _region(0, 2, (0, 0, 2, 1)), 1: _region(1, 3, (2, 0, 5, 1))}
    result = group_regions(regions, {0: {1}, 1: {0}}, image_area=100, strategy=SIZE_ONLY)

    assert result.num_merges == 1
    assert result.merge_history[0].new_id == result.root_id == 2
    assert result.root.size == 5


def test_disconnected_graph_is_rejected() -> None:
    regions = {i: _region(i, 1, (i, 0, i + 1, 1)) for i in range(4)}
    adjacency = {0: {1}, 1: {0}, 2: {3}, 3: {2}}  # two components

    with pytest.raises(ValueError, match="disconnected"):
        group_regions(regions, adjacency, image_area=100, strategy=SIZE_ONLY)


def test_empty_input_and_bad_image_area_are_rejected() -> None:
    with pytest.raises(ValueError, match="no initial regions"):
        group_regions({}, {}, image_area=100, strategy=SIZE_ONLY)
    regions = {0: _region(0, 1, (0, 0, 1, 1))}
    with pytest.raises(ValueError, match="image_area"):
        group_regions(regions, {0: set()}, image_area=0, strategy=SIZE_ONLY)


def test_malformed_adjacency_is_rejected() -> None:
    regions = {0: _region(0, 1, (0, 0, 1, 1)), 1: _region(1, 1, (1, 0, 2, 1))}
    with pytest.raises(ValueError, match="not symmetric"):
        group_regions(regions, {0: {1}, 1: set()}, image_area=100, strategy=SIZE_ONLY)
    with pytest.raises(ValueError, match="disagree"):
        group_regions(regions, {0: {1}, 1: {0}, 2: set()}, image_area=100, strategy=SIZE_ONLY)


def test_iccv_strategy_rejects_ijcv_descriptors_at_the_entry_point() -> None:
    """Phase 4's descriptor rules still apply to the grouping entry point."""
    texture = np.full(240, 1 / 240, dtype=np.float32)
    regions = {
        0: _region(0, 1, (0, 0, 1, 1), texture=texture),
        1: _region(1, 1, (1, 0, 2, 1), texture=texture),
    }
    with pytest.raises(ValueError, match="not a iccv2011 descriptor"):
        group_regions(regions, {0: {1}, 1: {0}}, image_area=100, strategy=ICCV2011)


def test_missing_descriptors_for_the_selected_strategy_are_rejected() -> None:
    regions = {0: _region(0, 1, (0, 0, 1, 1)), 1: _region(1, 1, (1, 0, 2, 1))}
    with pytest.raises(ValueError, match="no color_hist"):
        group_regions(regions, {0: {1}, 1: {0}}, image_area=100, strategy=IJCV2013_ALL)


# ----------------------------------------------------------------------
# Architectural invariants
# ----------------------------------------------------------------------


def test_inputs_are_not_mutated() -> None:
    regions, adjacency = _chain()
    regions_snapshot = {rid: (r.size, r.bbox.as_tuple()) for rid, r in regions.items()}
    adjacency_snapshot = {rid: set(n) for rid, n in adjacency.items()}

    group_regions(regions, adjacency, image_area=100, strategy=SIZE_ONLY)

    assert set(regions) == {0, 1, 2}
    assert {rid: (r.size, r.bbox.as_tuple()) for rid, r in regions.items()} == regions_snapshot
    assert adjacency == adjacency_snapshot


def test_grouping_signature_takes_no_image_or_label_map() -> None:
    """The API cannot touch pixels: there is nothing pixel-shaped to pass in."""
    import inspect

    parameters = set(inspect.signature(group_regions).parameters)
    assert parameters == {"regions", "adjacency", "image_area", "strategy", "on_merge"}
    assert not parameters & {"image", "label_map", "color_image", "pixels"}


def test_end_to_end_on_a_real_segmentation() -> None:
    """Phases 1-5 chained: the hierarchy is built from descriptors alone."""
    from segmentation.felzenszwalb import segment_image
    from selective_search.adjacency import build_adjacency
    from selective_search.color_hist import attach_color_histograms
    from selective_search.color_space import convert_color_space
    from selective_search.region import build_regions
    from selective_search.texture_hist import attach_texture_histograms

    rng = np.random.default_rng(3)
    image = rng.integers(0, 256, size=(24, 32, 3)).astype(np.uint8)
    label_map = segment_image(image, k=100.0, min_size=10).label_map
    color_image = convert_color_space(image, "rgb")

    regions = build_regions(label_map)
    attach_color_histograms(regions, color_image, label_map)
    attach_texture_histograms(regions, color_image, label_map)
    adjacency = build_adjacency(label_map)

    result = group_regions(regions, adjacency, int(label_map.size), IJCV2013_ALL)

    initial_count = len(regions)
    assert result.num_merges == initial_count - 1
    assert result.num_generated_regions == 2 * initial_count - 1
    assert result.root.size == int(label_map.size)
    assert result.root.bbox.as_tuple() == (0, 0, label_map.shape[1], label_map.shape[0])
    # Merged descriptors stay valid probability distributions.
    for region in result.iter_regions():
        assert region.color_hist is not None and region.texture_hist is not None
        assert region.color_hist.sum() == pytest.approx(1.0, abs=1e-4)
        assert region.texture_hist.sum() == pytest.approx(1.0, abs=1e-4)
    # Similarities are within the strategy's range.
    for record in result.merge_history:
        assert 0.0 <= record.similarity <= IJCV2013_ALL.maximum


def test_describe_reports_the_counters() -> None:
    regions, adjacency = _chain()
    result = group_regions(regions, adjacency, image_area=100, strategy=SIZE_ONLY)
    text = result.describe()
    assert "initial regions   : 3" in text
    assert "merges            : 2" in text
    assert "generated regions : 5" in text
    assert isinstance(result, GroupingResult)
