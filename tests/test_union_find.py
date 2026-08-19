"""Tests for the disjoint-set forest (Phase 1).

Every case uses a hand-checkable number of elements so the expected parent /
size / component structure can be derived on paper.
"""

from __future__ import annotations

import numpy as np
import pytest

from segmentation.union_find import DisjointSetForest


def test_initial_state_is_all_singletons() -> None:
    forest = DisjointSetForest(5)
    assert forest.num_elements == 5
    assert forest.num_components == 5
    assert [forest.find(i) for i in range(5)] == [0, 1, 2, 3, 4]
    assert [forest.size_of(i) for i in range(5)] == [1, 1, 1, 1, 1]


def test_empty_forest() -> None:
    forest = DisjointSetForest(0)
    assert forest.num_elements == 0
    assert forest.num_components == 0
    labels, count = forest.component_labels()
    assert labels.shape == (0,)
    assert count == 0


def test_negative_size_rejected() -> None:
    with pytest.raises(ValueError):
        DisjointSetForest(-1)


def test_union_makes_elements_connected() -> None:
    forest = DisjointSetForest(6)
    forest.union(0, 1)
    forest.union(2, 3)
    assert forest.connected(0, 1)
    assert forest.connected(2, 3)
    assert not forest.connected(1, 2)
    assert forest.num_components == 4


def test_connectivity_is_transitive() -> None:
    forest = DisjointSetForest(4)
    forest.union(0, 1)
    forest.union(1, 2)
    # 0 and 2 were never unioned directly.
    assert forest.connected(0, 2)
    assert forest.find(0) == forest.find(2)
    assert forest.num_components == 2


def test_repeated_union_is_idempotent() -> None:
    forest = DisjointSetForest(3)
    root = forest.union(0, 1)
    assert forest.num_components == 2
    assert forest.union(0, 1) == root
    assert forest.union(1, 0) == root
    assert forest.num_components == 2


def test_component_sizes_are_sums_of_merged_sizes() -> None:
    """Paper, Section 4.1: |C_new| = |C_1| + |C_2|."""
    forest = DisjointSetForest(7)
    forest.union(0, 1)
    forest.union(2, 3)
    forest.union(0, 2)  # merges {0,1} with {2,3}
    for element in (0, 1, 2, 3):
        assert forest.size_of(element) == 4
    for element in (4, 5, 6):
        assert forest.size_of(element) == 1
    assert forest.num_components == 4


def test_size_of_root_matches_size_of() -> None:
    forest = DisjointSetForest(4)
    forest.union(0, 1)
    forest.union(1, 2)
    root = forest.find(0)
    assert forest.size_of_root(root) == forest.size_of(0) == 3


def test_union_returns_surviving_root_after_rank_swap() -> None:
    """Union by rank may keep the *second* argument's root; the return value must be right."""
    forest = DisjointSetForest(4)
    deep_root = forest.union(0, 1)  # rank 1
    assert forest.rank_of_root(deep_root) == 1
    # element 2 is still a rank-0 singleton, so the rank-1 tree must survive.
    surviving = forest.union(2, deep_root)
    assert surviving == deep_root
    assert forest.find(2) == deep_root


def test_path_compression_flattens_the_walked_path() -> None:
    forest = DisjointSetForest(4)
    # Force a chain 3 -> 2 -> 1 -> 0 by writing the parents directly, so the
    # test targets find() rather than union-by-rank.
    forest._parent[3] = 2  # noqa: SLF001 - deliberately building a degenerate chain
    forest._parent[2] = 1  # noqa: SLF001
    forest._parent[1] = 0  # noqa: SLF001

    assert forest.find(3) == 0
    parents = forest.parent_array()
    # After one find(3), every node on the path points straight at the root.
    assert parents.tolist() == [0, 0, 0, 0]


def test_union_by_rank_keeps_the_tree_shallow() -> None:
    """Chaining n-1 unions must not build a depth-(n-1) path."""
    n = 128
    forest = DisjointSetForest(n)
    for i in range(1, n):
        forest.union(0, i)

    parents = forest.parent_array()
    depths = []
    for node in range(n):
        depth = 0
        while parents[node] != node:
            node = int(parents[node])
            depth += 1
        depths.append(depth)
    # Union by rank guarantees height <= log2(n); here it is in fact 1.
    assert max(depths) <= int(np.log2(n)) + 1
    assert forest.num_components == 1


def test_flatten_returns_root_of_every_element() -> None:
    forest = DisjointSetForest(6)
    forest.union(0, 1)
    forest.union(1, 2)
    forest.union(4, 5)

    roots = forest.flatten()
    assert roots.shape == (6,)
    assert roots.dtype == np.int32
    assert roots[0] == roots[1] == roots[2]
    assert roots[4] == roots[5]
    assert roots[3] == 3
    assert len(set(roots.tolist())) == forest.num_components == 3
    # flatten() writes the compression back: every parent is now a root.
    parents = forest.parent_array()
    assert np.array_equal(parents[parents], parents)


def test_component_labels_are_contiguous_and_deterministic() -> None:
    forest = DisjointSetForest(6)
    forest.union(3, 5)
    forest.union(0, 2)

    labels, count = forest.component_labels()
    assert labels.shape == (6,)
    assert labels.dtype == np.int32
    assert count == 4
    assert sorted(set(labels.tolist())) == [0, 1, 2, 3]
    assert labels[0] == labels[2]
    assert labels[3] == labels[5]
    # Labels follow first appearance in element order -> element 0 is component 0,
    # element 1 (the next unseen component) is component 1, and so on.
    assert labels.tolist() == [0, 1, 0, 2, 3, 2]


def test_component_sizes_align_with_labels() -> None:
    forest = DisjointSetForest(5)
    forest.union(0, 1)
    forest.union(1, 2)

    labels, count = forest.component_labels()
    sizes = forest.component_sizes()
    assert sizes.shape == (count,)
    assert sizes.sum() == 5
    assert sizes[labels[0]] == 3
