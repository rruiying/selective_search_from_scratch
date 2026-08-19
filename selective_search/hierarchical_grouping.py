"""Phase 5: the greedy hierarchical grouping at the heart of Selective Search.

Reference
---------
J. R. R. Uijlings, K. E. A. van de Sande, T. Gevers, A. W. M. Smeulders,
"Selective Search for Object Recognition", IJCV 2013, Section 3.1, Algorithm 1
("Hierarchical Grouping Algorithm"), quoted verbatim::

    Obtain initial regions R = {r_1, ..., r_n} using [13]
    Initialise similarity set S = 0
    foreach Neighbouring region pair (r_i, r_j) do
        Calculate similarity s(r_i, r_j)
        S = S u s(r_i, r_j)
    while S != 0 do
        Get highest similarity s(r_i, r_j) = max(S)
        Merge corresponding regions r_t = r_i u r_j
        Remove similarities regarding r_i : S = S \\ s(r_i, r_*)
        Remove similarities regarding r_j : S = S \\ s(r_*, r_j)
        Calculate similarity set S_t between r_t and its neighbours
        S = S u S_t
        R = R u r_t
    Extract object location boxes L from all regions in R

and van de Sande et al., ICCV 2011, Section 3.1: "we use a greedy algorithm which
iteratively groups the two most similar regions together and calculates the
similarities between this new region and its neighbours.  We continue until the
whole image becomes a single region.  As potential object locations, we consider
either all segments throughout the hierarchy (including initial segments), or we
consider the tight bounding boxes around these segments."

Note the last line of Algorithm 1: proposals come from **all** regions in ``R``,
so nothing generated here may be discarded -- ``R`` only grows.

Active regions versus generated regions
---------------------------------------
These are different counters and this module keeps them apart::

    after k merges:   active = N0 - k        generated = N0 + k

Run to completion on a connected adjacency graph, that gives ``N0 - 1`` merges,
one active region (the root), and ``2*N0 - 1`` regions in total.  The reference
implementation allocates exactly that much room up front --
``Image2HierarchicalGrouping.m``: ``blobStruct.colourHist = zeros(..., numBlobs *
2 - 1)`` -- and its ``hierarchy`` array is a child -> parent map recreated by
``RecreateBlobHierarchy.m`` (``n = find(hierarchy == i)``, which "can not merge
more than 2 blobs").  :class:`GroupingResult` mirrors both.

No pixels, by construction
--------------------------
:func:`group_regions` takes no image and no label map, and there is no callback
through which one could reach them.  Everything after Phase 3 runs on region
metadata alone: two histograms, a size, a bounding box and a sparse neighbour
set.  That is exactly what IJCV 2013, Section 3.2 demands of the similarity
features -- "the features of region r_t need to be calculated from the features
of r_i and r_j without accessing the image pixels" -- and it is why the
descriptors are merged with eq. (2) rather than recomputed.

What Phase 6 will need from this
--------------------------------
IJCV 2013, Section 3.3 ranks proposals by "the position value v_i^j as RND x i",
where "r_i^j [is] the region which is created at position i in the hierarchy,
where i = 1 represents the top of the hierarchy".  That position is the reverse
of the creation order, which :attr:`GroupingResult.merge_history` records, so
proposal generation needs no extra bookkeeping here.
"""

from __future__ import annotations

import heapq
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterator

import numpy as np

from selective_search.adjacency import AdjacencyGraph, validate_adjacency
from selective_search.histogram import merge_histograms
from selective_search.region import Region
from selective_search.similarity import (
    IJCV2013_ALL,
    SimilarityStrategy,
    similarity_unchecked,
    validate_similarity_inputs,
)

__all__ = [
    "MergeRecord",
    "GroupingResult",
    "merge_regions",
    "group_regions",
]

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MergeRecord:
    """One accepted merge, in the order it happened.

    Attributes
    ----------
    left_id, right_id : int
        The two regions that were merged.  ``left_id < right_id`` always, since
        pairs are held in canonical order.
    new_id : int
        Id of the region created by this merge.
    similarity : float
        The similarity that won the round, in ``[0, strategy.maximum]``.
    active_count_after : int
        Number of still-active regions once this merge was applied.  Starts at
        ``N0 - 1`` and ends at 1.
    """

    left_id: int
    right_id: int
    new_id: int
    similarity: float
    active_count_after: int


@dataclass
class GroupingResult:
    """The complete hierarchy produced by one grouping run.

    Attributes
    ----------
    all_regions : dict[int, Region]
        **Every** region ever generated -- the initial ones and every merged one
        -- keyed by id.  ``2*N0 - 1`` entries after a complete run.  Child
        regions are never modified or overwritten, so the whole hierarchy stays
        inspectable; this is the set Algorithm 1 calls ``R`` and from which
        Phase 6 will "extract object location boxes L".
    merge_history : list[MergeRecord]
        The ``N0 - 1`` merges in the order they were applied.
    initial_region_ids : tuple[int, ...]
        Ids of the regions the run started from, in increasing order.
    root_id : int
        The single region left active at the end (the whole image).
    parent : dict[int, int]
        Child id -> id of the region it was merged into.  Every region except
        the root appears exactly once.  This is the reference implementation's
        ``hierarchy`` array in dict form.
    strategy : SimilarityStrategy
        The similarity strategy this hierarchy was built with.
    image_area : int
        ``size(im)`` used by the size and fill terms.
    """

    all_regions: dict[int, Region]
    merge_history: list[MergeRecord]
    initial_region_ids: tuple[int, ...]
    root_id: int
    parent: dict[int, int] = field(default_factory=dict)
    strategy: SimilarityStrategy = IJCV2013_ALL
    image_area: int = 0

    @property
    def num_initial_regions(self) -> int:
        """``N0``."""
        return len(self.initial_region_ids)

    @property
    def num_merges(self) -> int:
        """Number of merges performed; ``N0 - 1`` for a complete run."""
        return len(self.merge_history)

    @property
    def num_generated_regions(self) -> int:
        """Total regions ever generated; ``2*N0 - 1`` for a complete run."""
        return len(self.all_regions)

    @property
    def root(self) -> Region:
        """The region covering the whole image."""
        return self.all_regions[self.root_id]

    def children_of(self, region_id: int) -> tuple[int, int] | None:
        """Return the two regions merged to create ``region_id``, or ``None`` if initial."""
        for record in self.merge_history:
            if record.new_id == region_id:
                return (record.left_id, record.right_id)
        return None

    def iter_regions(self) -> Iterator[Region]:
        """Iterate over all generated regions in increasing id order."""
        for region_id in sorted(self.all_regions):
            yield self.all_regions[region_id]

    def describe(self) -> str:
        """Return a short human-readable summary of the hierarchy."""
        return (
            f"initial regions   : {self.num_initial_regions}\n"
            f"merges            : {self.num_merges}\n"
            f"generated regions : {self.num_generated_regions}\n"
            f"root region       : id={self.root_id} size={self.root.size} "
            f"bbox={self.root.bbox.as_tuple()}"
        )


def merge_regions(region_a: Region, region_b: Region, new_id: int) -> Region:
    """Merge two regions into their union, without looking at any pixel.

    Reference
    ---------
    Uijlings et al., IJCV 2013, Section 3.2.  Sizes add ("The size of a resulting
    region is simply the sum of its constituents: size(r_t) = size(r_i) +
    size(r_j)"), histograms propagate by eq. (2), and the bounding box of the
    union is the union of the boxes ("the bounding box around two regions can be
    easily derived from these").

    Mathematical definition
    -----------------------
    ::

        size(r_t)  = size(r_a) + size(r_b)
        bbox(r_t)  = [min x1, min y1, max x2, max y2)
        C_t        = (size(r_a) C_a + size(r_b) C_b) / (size(r_a) + size(r_b))
        T_t        = same rule (eq. (2) applies to texture "in the same way")

    Parameters
    ----------
    region_a, region_b : Region
        Two distinct, disjoint regions.
    new_id : int
        Id for the merged region.

    Returns
    -------
    Region
        A **new** object; neither input is modified, so the children stay valid
        members of the hierarchy.  A descriptor that is ``None`` on both inputs
        stays ``None``; a descriptor present on only one of them is an error,
        because the merge rule needs both.

    Complexity
    ----------
    ``O(D_color + D_texture)``.
    """
    if region_a.id == region_b.id:
        raise ValueError(f"cannot merge region {region_a.id} with itself")
    color_hist = _merge_optional(
        region_a.color_hist, region_a.size, region_b.color_hist, region_b.size, "color_hist"
    )
    texture_hist = _merge_optional(
        region_a.texture_hist, region_a.size, region_b.texture_hist, region_b.size, "texture_hist"
    )
    return Region(
        id=new_id,
        size=region_a.size + region_b.size,
        bbox=region_a.bbox.union(region_b.bbox),
        color_hist=color_hist,
        texture_hist=texture_hist,
    )


def _merge_optional(
    histogram_a: np.ndarray | None,
    size_a: int,
    histogram_b: np.ndarray | None,
    size_b: int,
    name: str,
) -> np.ndarray | None:
    """Apply eq. (2) when both descriptors exist; pass through ``None`` when neither does."""
    if histogram_a is None and histogram_b is None:
        return None
    if histogram_a is None or histogram_b is None:
        raise ValueError(
            f"cannot merge {name}: one region has it and the other does not; "
            "attach the Phase 3 descriptors to every region or to none"
        )
    return merge_histograms(histogram_a, size_a, histogram_b, size_b)


def _connected_components(adjacency: AdjacencyGraph) -> list[set[int]]:
    """Return the connected components of the region adjacency graph."""
    unvisited = set(adjacency)
    components: list[set[int]] = []
    while unvisited:
        start = min(unvisited)
        component = {start}
        queue = deque([start])
        unvisited.discard(start)
        while queue:
            node = queue.popleft()
            for neighbour in adjacency[node]:
                if neighbour in unvisited:
                    unvisited.discard(neighbour)
                    component.add(neighbour)
                    queue.append(neighbour)
        components.append(component)
    return components


def group_regions(
    regions: dict[int, Region],
    adjacency: AdjacencyGraph,
    image_area: int,
    strategy: SimilarityStrategy = IJCV2013_ALL,
    *,
    on_merge: Callable[[MergeRecord], None] | None = None,
) -> GroupingResult:
    """Run Algorithm 1: greedily merge the most similar adjacent regions.

    Reference
    ---------
    Uijlings et al., IJCV 2013, Section 3.1, Algorithm 1 (quoted in the module
    docstring); van de Sande et al., ICCV 2011, Section 3.1.

    Parameters
    ----------
    regions : dict[int, Region]
        Initial regions from Phase 2, carrying whatever descriptors ``strategy``
        needs (Phase 3).  Neither the dict nor the ``Region`` objects are
        modified.
    adjacency : dict[int, set[int]]
        The Phase 2 region adjacency graph over exactly those region ids.  Not
        modified.
    image_area : int
        ``size(im) = H * W``, for the size and fill terms.
    strategy : SimilarityStrategy
        Phase 4 strategy.  Its descriptor requirements are enforced here, so an
        ICCV 2011 strategy cannot be run on IJCV 2013 descriptors.
    on_merge : callable, optional
        Called with each :class:`MergeRecord` as it is accepted, for tracing.
        It receives only the record -- there is deliberately no hook that could
        reach the image.

    Returns
    -------
    GroupingResult
        The full hierarchy: every generated region, the merge history, the
        child -> parent map and the root id.

    Raises
    ------
    ValueError
        If ``regions`` is empty, the adjacency graph does not match the region
        set or violates its invariants, the descriptors do not suit the
        strategy, or the adjacency graph is **disconnected** (see below).

    Notes
    -----
    IMPLEMENTATION NOTE (disconnected input):
        Both papers describe grouping that continues "until the whole image
        becomes a single region", and Algorithm 1's loop condition
        (``while S != 0``) reaches that state only when the adjacency graph is
        connected.  On a disconnected graph the loop would simply run out of
        similarities and leave several roots behind, silently.  Rather than
        return a forest that no longer matches the papers, this function rejects
        such input and names the components.  Phase 2 adjacency built from a
        label map is always connected, so this is a guard against malformed
        hand-built input, not a normal path.

    IMPLEMENTATION NOTE (tie-breaking):
        Neither paper nor the released code (``BlobStruct2HierarchicalGrouping``
        ships as an obfuscated P-file) says what happens when two pairs have
        exactly equal similarity.  Here the heap entry is
        ``(-similarity, left_id, right_id)`` with ``left_id < right_id``, so ties
        are resolved lexicographically by the pair's region ids -- lowest ids
        merge first.  Every comparison is therefore total and no ordering ever
        depends on ``set`` iteration order, which makes repeated runs
        byte-identical.

    Complexity
    ----------
    With ``R = N0`` initial regions, ``E`` initial adjacency edges and descriptor
    dimension ``D = D_color + D_texture``:

    * initialisation: ``O(E * D)`` for the similarities plus ``O(E log E)`` heap
      pushes, and one ``O(R * D)`` validation sweep;
    * each merge: ``O(D)`` to merge the descriptors, ``O(deg(a) + deg(b))`` to
      rewire adjacency, and ``O(deg(t) * D)`` for the new similarities, plus
      ``O(deg(t) log H)`` pushes into a heap of size ``H``;
    * over the whole run the merge cost sums to ``O(P * D + P log P)`` where
      ``P = E + sum_t deg(t)`` is the number of pair similarities ever computed.
      ``P`` is not bounded by ``E``: merging grows degrees, and in the worst case
      (a region that absorbs everything) it degenerates to ``O(R^2)``.  On real
      segmentations the degrees stay small, so ``P`` is a small multiple of
      ``E``.  Claiming a flat ``O(N log N)`` would ignore both ``D`` and the
      evolving degrees.

    Stale heap entries are discarded lazily, so the heap may hold up to ``P``
    entries; that trades memory for never having to search or rebuild it.
    """
    if not regions:
        raise ValueError("no initial regions given")
    if image_area <= 0:
        raise ValueError(f"image_area must be positive, got {image_area}")

    # Phase 2 invariants (symmetry, no self-loops, node set == region set) and
    # Phase 4 descriptor compatibility -- both checked exactly once, so the merge
    # loop below can use the unchecked similarity.
    validate_adjacency(adjacency, regions)
    validate_similarity_inputs(regions, image_area, strategy)

    components = _connected_components(adjacency)
    if len(components) > 1:
        sizes = sorted((len(component) for component in components), reverse=True)
        raise ValueError(
            f"the region adjacency graph is disconnected: {len(components)} components "
            f"with sizes {sizes[:5]}{'...' if len(sizes) > 5 else ''}. Selective Search "
            "groups until the whole image is a single region, which requires a connected "
            "graph; adjacency built from a label map always is."
        )

    all_regions: dict[int, Region] = dict(regions)
    working_adjacency: dict[int, set[int]] = {
        region_id: set(neighbours) for region_id, neighbours in adjacency.items()
    }
    active: set[int] = set(regions)
    initial_region_ids = tuple(sorted(regions))
    next_id = max(initial_region_ids) + 1

    logger.debug(
        "[grouping] initial active regions: %d  initial adjacency edges: %d  strategy: %s",
        len(active),
        sum(len(n) for n in working_adjacency.values()) // 2,
        strategy.active_terms,
    )

    # Step 1 of Algorithm 1: one entry per *unique* neighbouring pair, i.e. O(E)
    # similarities and not O(R^2).
    heap: list[tuple[float, int, int]] = []
    for region_id, neighbours in working_adjacency.items():
        for neighbour in neighbours:
            if region_id < neighbour:  # canonical order: each pair exactly once
                heapq.heappush(
                    heap,
                    _heap_entry(all_regions, region_id, neighbour, image_area, strategy),
                )

    merge_history: list[MergeRecord] = []
    parent: dict[int, int] = {}

    while heap:
        negative_similarity, left_id, right_id = heapq.heappop(heap)
        # Stale-entry test: a pair is obsolete exactly when one of its regions
        # has already been merged away.  Region ids increase monotonically and
        # are never reused, so an inactive id can never become active again --
        # which is what makes this single check sufficient, with no version
        # counters or heap surgery.
        if left_id not in active or right_id not in active:
            continue

        merged = merge_regions(all_regions[left_id], all_regions[right_id], next_id)
        all_regions[next_id] = merged
        parent[left_id] = next_id
        parent[right_id] = next_id

        # Adjacency: N(t) = (N(a) u N(b)) \ {a, b}
        neighbours = (working_adjacency.pop(left_id) | working_adjacency.pop(right_id)) - {
            left_id,
            right_id,
        }
        for neighbour in neighbours:
            neighbour_set = working_adjacency[neighbour]
            neighbour_set.discard(left_id)
            neighbour_set.discard(right_id)
            neighbour_set.add(next_id)
        working_adjacency[next_id] = neighbours

        active.discard(left_id)
        active.discard(right_id)
        active.add(next_id)

        record = MergeRecord(
            left_id=left_id,
            right_id=right_id,
            new_id=next_id,
            similarity=-negative_similarity,
            active_count_after=len(active),
        )
        merge_history.append(record)
        logger.debug(
            "[grouping] merge %d: %d + %d -> %d  similarity=%.6f  active=%d",
            len(merge_history),
            left_id,
            right_id,
            next_id,
            record.similarity,
            record.active_count_after,
        )
        if on_merge is not None:
            on_merge(record)

        # Only similarities involving the new region are (re)computed.
        for neighbour in neighbours:
            heapq.heappush(
                heap, _heap_entry(all_regions, next_id, neighbour, image_area, strategy)
            )
        next_id += 1

    if len(active) != 1:  # pragma: no cover - impossible for a connected graph
        raise RuntimeError(
            f"grouping ended with {len(active)} active regions; expected exactly one"
        )
    root_id = next(iter(active))

    if len(initial_region_ids) == 1:
        # Mirrors the reference's own guard in Image2HierarchicalGrouping.m:
        # warning('Oversegmentation results in a single region only').
        logger.warning("[grouping] the segmentation has a single region; no merges possible")

    logger.debug(
        "[grouping] done: %d merges, %d regions generated, root=%d",
        len(merge_history),
        len(all_regions),
        root_id,
    )
    return GroupingResult(
        all_regions=all_regions,
        merge_history=merge_history,
        initial_region_ids=initial_region_ids,
        root_id=root_id,
        parent=parent,
        strategy=strategy,
        image_area=image_area,
    )


def _heap_entry(
    all_regions: dict[int, Region],
    region_id: int,
    other_id: int,
    image_area: int,
    strategy: SimilarityStrategy,
) -> tuple[float, int, int]:
    """Build a min-heap entry for one region pair.

    ``heapq`` is a min-heap and we want the *largest* similarity first, hence the
    negated key.  The remaining two fields are the canonical pair ``(low, high)``
    and serve as the documented tie-break; they also make every entry unique, so
    tuple comparison never has to fall back on anything undefined.
    """
    left_id, right_id = (region_id, other_id) if region_id < other_id else (other_id, region_id)
    value = similarity_unchecked(
        all_regions[left_id], all_regions[right_id], image_area, strategy
    )
    return (-value, left_id, right_id)
