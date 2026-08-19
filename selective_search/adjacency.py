"""Phase 2: the sparse Region Adjacency Graph (RAG) over a label map.

Data representation
-------------------
The RAG is a **sparse** structure::

    adjacency: dict[int, set[int]]      region id -> set of neighbouring ids

not a dense ``R x R`` boolean matrix.  "Adjacency matrix" is a useful
*mathematical* picture -- the graph is the support of a symmetric ``R x R``
relation with a zero diagonal -- but materialising that matrix costs
``O(R^2)``: on a real image at k=50 with no minimum size, ``R`` is around 8000,
so the matrix would be 64 million entries (512 MB as doubles) of which only
~0.05% are non-zero.  The dict-of-sets costs ``O(R + E)`` and gives ``O(1)``
neighbour lookup, which is what the Phase 5 grouping loop needs.

IMPLEMENTATION NOTE:
    The reference implementation *does* build the dense matrix
    (``mexFelzenSegmentIndex.cpp``: ``out[2] = mxCreateDoubleMatrix(num_css,
    num_css, mxREAL)``).  That is affordable there because it always runs with
    ``minSize >= 50``, which keeps ``R`` in the hundreds.  We keep the same graph
    but a sparse container, so the code also survives ``min_size = 0``.

Invariants guaranteed by :func:`build_adjacency`
------------------------------------------------
* every label present in the label map is a key (isolated regions map to an
  empty set);
* symmetry: ``b in adjacency[a]`` iff ``a in adjacency[b]``;
* no self-loops: ``a not in adjacency[a]``;
* no duplicates (the values are sets);
* closed: every id mentioned as a neighbour is itself a key.
"""

from __future__ import annotations

import numpy as np

from selective_search.region import Region, validate_label_map

__all__ = [
    "AdjacencyGraph",
    "ADJACENCY_CONNECTIVITY",
    "build_adjacency",
    "adjacency_edges",
    "num_adjacency_edges",
    "validate_adjacency",
]

#: A sparse region adjacency graph: region id -> set of neighbouring region ids.
AdjacencyGraph = dict[int, set[int]]

#: Neighbourhoods this module can build.  ``4`` is the Selective Search
#: reference behaviour and the default; see :func:`build_adjacency`.
ADJACENCY_CONNECTIVITY: tuple[int, ...] = (4, 8)

#: Neighbour offsets ``(dy, dx)`` enumerating each unordered pixel pair once.
_PAIR_OFFSETS: dict[int, tuple[tuple[int, int], ...]] = {
    4: ((0, 1), (1, 0)),
    8: ((0, 1), (1, 0), (1, 1), (1, -1)),
}


def build_adjacency(label_map: np.ndarray, *, connectivity: int = 4) -> AdjacencyGraph:
    """Build the sparse region adjacency graph of a label map.

    Purpose
    -------
    Two regions are adjacent when at least one pixel of one touches a pixel of
    the other.  Phase 5 only ever computes similarities between adjacent
    regions, so this graph is what keeps the grouping loop sub-quadratic.

    Connectivity: provenance
    ------------------------
    **The Selective Search papers do not define the neighbourhood.**  Uijlings
    et al. (IJCV 2013, Algorithm 1) only say "foreach Neighbouring region pair
    (r_i, r_j)" and van de Sande et al. (ICCV 2011, Section 3.1) only say
    "calculates the similarities between this new region and its neighbours".
    (IJCV 2013 Section 5.1.2 does mention "4 and 8 neighbours", but that passage
    is about Local Binary Pattern *texture descriptors*, not region adjacency.)

    The authors' released code settles it: in
    ``SelectiveSearchCodeIJCV/Dependencies/FelzenSegment/mexFelzenSegmentIndex.cpp``
    (J. Uijlings, 2012) the neighbour matrix is filled while scanning the index
    image, marking only the pixel above (``mprev``, the previous ``y`` in the
    same column) and the pixel to the left (``prevHori`` at ``x-1``).  No
    diagonal is ever tested, so the reference adjacency is the
    **4-neighbourhood**, which is the default here.

    IMPLEMENTATION NOTE:
        Note the asymmetry this creates inside the pipeline, which is the
        reference's behaviour and not an oversight on our side: Phase 1 builds
        its *pixel* graph with 8-connectivity (Felzenszwalb & Huttenlocher, IJCV
        2004, Section 5), so a region may be 8-connected internally, while
        *region* adjacency is decided with 4-connectivity.  Two regions that meet
        only at a corner are therefore **not** neighbours by default.
        ``connectivity=8`` is offered for ablation experiments only.

    IMPLEMENTATION NOTE:
        The reference initialises ``mprev`` to the label of the pixel at
        ``y = 0`` of the current column, so its matrix picks up a self-entry
        ``nn[m][m] = 1`` for every region touching the first row.  We drop
        self-loops instead: merging a region with itself is meaningless, and the
        grouping loop would have to skip the diagonal anyway.

    Parameters
    ----------
    label_map : numpy.ndarray
        Shape ``(H, W)``, integer dtype, non-negative labels.  Same contract as
        :func:`selective_search.region.build_regions`; labels need not be
        contiguous.
    connectivity : int
        ``4`` (default, reference behaviour) or ``8`` (adds corner contact).

    Returns
    -------
    dict[int, set[int]]
        Sparse adjacency graph; see the module docstring for the invariants.
        Keys are inserted in increasing label order.

    Shape notes
    -----------
    ``(H, W)`` dense array -> sparse graph with ``R`` nodes and ``E_RAG`` edges.
    ``E_RAG`` is bounded by ``3R - 6`` for a planar-ish 4-neighbour RAG, i.e.
    ``O(R)``, and is nowhere near ``R^2``.

    Complexity
    ----------
    A constant number of neighbouring pixel pairs is examined per pixel:
    ``2 * H * W`` pairs for 4-connectivity, ``4 * H * W`` for 8-connectivity, all
    extracted with array slicing.  Deduplicating those pairs costs one sort,
    ``O(P log P)`` with ``P <= 4 H W``, so the whole call is
    ``O(H W log(H W))`` time and ``O(H W)`` peak memory, output ``O(R + E_RAG)``.

    IMPLEMENTATION NOTE:
        A Python ``set`` of ``(a, b)`` tuples would make the deduplication
        ``O(H W)`` expected instead of ``O(H W log H W)``, but it interprets one
        loop iteration per pixel pair (~1.2 million on a 600x512 image) and
        measures roughly an order of magnitude slower than the vectorised sort.
    """
    if connectivity not in _PAIR_OFFSETS:
        raise ValueError(
            f"connectivity must be one of {list(_PAIR_OFFSETS)}, got {connectivity}"
        )
    array = validate_label_map(label_map)
    height, width = array.shape

    first_blocks: list[np.ndarray] = []
    second_blocks: list[np.ndarray] = []
    for dy, dx in _PAIR_OFFSETS[connectivity]:
        # All offsets have dy >= 0, so only dx can be negative (down-left).
        y_stop = height - dy
        x_start, x_stop = (0, width - dx) if dx >= 0 else (-dx, width)
        if y_stop <= 0 or x_stop <= x_start:
            continue  # image too small for this offset
        first_blocks.append(array[0:y_stop, x_start:x_stop].reshape(-1))
        second_blocks.append(array[dy : y_stop + dy, x_start + dx : x_stop + dx].reshape(-1))

    adjacency: AdjacencyGraph = {int(label): set() for label in np.unique(array).tolist()}
    if not first_blocks:
        return adjacency  # single-pixel image: one region, no pairs

    first = np.concatenate(first_blocks)
    second = np.concatenate(second_blocks)

    # Keep only pairs that cross a region boundary, then canonicalise each
    # unordered pair as (low, high) so that (a, b) and (b, a) deduplicate.
    differing = first != second
    low = np.minimum(first[differing], second[differing])
    high = np.maximum(first[differing], second[differing])

    for label_a, label_b in _unique_pairs(low, high):
        adjacency[label_a].add(label_b)
        adjacency[label_b].add(label_a)
    return adjacency


def _unique_pairs(low: np.ndarray, high: np.ndarray) -> list[tuple[int, int]]:
    """Deduplicate canonical ``(low, high)`` label pairs.

    Two paths, both vectorised:

    * the fast one packs each pair into a single ``int64`` key ``low * S + high``
      and sorts that, which is valid while ``S = max_label + 1`` satisfies
      ``S * S < 2**63``;
    * otherwise (absurdly large label values) it falls back to
      ``numpy.unique(..., axis=0)``, which sorts row-wise and is slower but has
      no range limit.

    Returns
    -------
    list of (int, int)
        Each unordered adjacent pair exactly once, ``low < high``.
    """
    if low.size == 0:
        return []

    stride = int(high.max()) + 1
    # low * stride + high must stay inside int64: that needs stride^2 <= 2**63 - 1.
    max_stride = int(np.sqrt(np.iinfo(np.int64).max))
    if stride > max_stride:
        pairs = np.unique(np.stack([low, high], axis=1), axis=0)
        return [(int(a), int(b)) for a, b in pairs]

    keys = np.unique(low.astype(np.int64) * stride + high.astype(np.int64))
    return [(int(key // stride), int(key % stride)) for key in keys.tolist()]


def adjacency_edges(adjacency: AdjacencyGraph) -> list[tuple[int, int]]:
    """Return every undirected edge once, as sorted ``(a, b)`` tuples with ``a < b``.

    Parameters
    ----------
    adjacency : dict[int, set[int]]

    Returns
    -------
    list of (int, int)
        Sorted list of ``E_RAG`` unordered pairs.
    """
    edges = {(min(a, b), max(a, b)) for a, neighbours in adjacency.items() for b in neighbours}
    return sorted(edges)


def num_adjacency_edges(adjacency: AdjacencyGraph) -> int:
    """Return ``E_RAG``, the number of undirected edges in the graph."""
    return sum(len(neighbours) for neighbours in adjacency.values()) // 2


def validate_adjacency(
    adjacency: AdjacencyGraph,
    regions: dict[int, Region] | None = None,
) -> None:
    """Assert the RAG invariants, raising :class:`ValueError` on the first breach.

    Checks symmetry, absence of self-loops, and closure (every neighbour id is a
    key).  When ``regions`` is given, also checks that the graph's node set is
    exactly the region id set.

    This is a cheap ``O(R + E_RAG)`` consistency check meant for tests and the
    demo, not something the grouping loop should call per merge.
    """
    for node, neighbours in adjacency.items():
        if node in neighbours:
            raise ValueError(f"region {node} is its own neighbour")
        for neighbour in neighbours:
            if neighbour not in adjacency:
                raise ValueError(f"region {node} references unknown neighbour {neighbour}")
            if node not in adjacency[neighbour]:
                raise ValueError(
                    f"adjacency is not symmetric: {neighbour} in adjacency[{node}] "
                    f"but {node} not in adjacency[{neighbour}]"
                )
    if regions is not None and set(regions) != set(adjacency):
        missing = sorted(set(regions) - set(adjacency))
        extra = sorted(set(adjacency) - set(regions))
        raise ValueError(
            f"region ids and adjacency nodes disagree (missing: {missing}, extra: {extra})"
        )
