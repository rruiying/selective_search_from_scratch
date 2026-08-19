"""Disjoint-set forest (union-find) with union-by-rank and path compression.

Reference
---------
P. F. Felzenszwalb and D. P. Huttenlocher, "Efficient Graph-Based Image
Segmentation", IJCV 59(2):167-181, 2004.

Section 4.1 ("Implementation Issues and Running Time") states:

    "Our implementation maintains the segmentation S using a disjoint-set forest
     with union by rank and path compression (cf. Cormen et al., 1990). [...]
     Steps 1-3 of the algorithm take O(m alpha(m)) time, where alpha is the very
     slow-growing inverse Ackerman's function."

and

    "The size of a component after a merge is simply the sum of the sizes of the
     two components being merged."

This module therefore maintains three parallel arrays of length ``n``:

    parent[i]  : int   index of the parent element (parent[r] == r iff r is a root)
    rank[i]    : int   upper bound on the height of the subtree rooted at i
                       (only meaningful for roots)
    size[i]    : int   number of elements in the component (only for roots)

Data-representation note
------------------------
This is *not* a dense image-shaped array structure: it is a forest of integer
pointers over ``n`` abstract elements.  The image-shaped ``(H, W)`` label map is
only produced at the very end by :meth:`DisjointSetForest.component_labels`.
Keeping the two representations separate is deliberate -- the segmentation
algorithm itself never needs to know that the elements are pixels.

Complexity
----------
With both union by rank and path compression, a sequence of ``m`` find/union
operations on ``n`` elements costs ``O(m * alpha(n))`` time, where ``alpha`` is
the inverse Ackermann function (``alpha(n) <= 4`` for any ``n`` that fits in
memory).  Each individual operation is therefore *amortized* almost constant
time, though a single ``find`` may still walk a path of length ``O(log n)``.

IMPLEMENTATION NOTE:
    ``parent`` / ``rank`` / ``size`` are stored as plain Python ``list`` objects
    rather than NumPy arrays.  The Felzenszwalb-Huttenlocher merge loop is
    inherently sequential (one edge at a time, in sorted order) and performs a
    few million scalar accesses on a 500x375 image.  Scalar indexing of a Python
    list is roughly 3x cheaper than scalar indexing of a NumPy array, because the
    latter has to box a NumPy scalar on every read.  Bulk/vectorised access is
    still offered through :meth:`flatten`, :meth:`parent_array` and
    :meth:`component_labels`, which convert to NumPy once.
"""

from __future__ import annotations

import numpy as np

__all__ = ["DisjointSetForest"]


class DisjointSetForest:
    """Union-find over ``num_elements`` elements labelled ``0 .. num_elements-1``.

    Parameters
    ----------
    num_elements : int
        Number of singleton components to start from.  For image segmentation
        this is ``H * W`` (Algorithm 1, Step 1: "Start with a segmentation S^0,
        where each vertex v_i is in its own component").

    Attributes
    ----------
    num_elements : int
        Total number of elements (constant).
    num_components : int
        Current number of disjoint components (decreases by exactly one per
        successful union).
    """

    __slots__ = ("_parent", "_rank", "_size", "_num_components")

    def __init__(self, num_elements: int) -> None:
        if num_elements < 0:
            raise ValueError(f"num_elements must be >= 0, got {num_elements}")
        self._parent: list[int] = list(range(num_elements))
        self._rank: list[int] = [0] * num_elements
        self._size: list[int] = [1] * num_elements
        self._num_components: int = num_elements

    # ------------------------------------------------------------------
    # basic properties
    # ------------------------------------------------------------------

    @property
    def num_elements(self) -> int:
        """Number of elements in the forest (``int``)."""
        return len(self._parent)

    @property
    def num_components(self) -> int:
        """Number of currently disjoint components (``int``)."""
        return self._num_components

    def __len__(self) -> int:
        return len(self._parent)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"DisjointSetForest(num_elements={self.num_elements}, "
            f"num_components={self._num_components})"
        )

    # ------------------------------------------------------------------
    # core operations
    # ------------------------------------------------------------------

    def find(self, x: int) -> int:
        """Return the root (component identifier) of the element ``x``.

        Uses iterative two-pass path compression: the first loop locates the
        root, the second re-points every node on the path directly at the root.
        The loop is written iteratively (not recursively) because a pathological
        chain on a 500x375 image would otherwise overflow Python's stack.

        Parameters
        ----------
        x : int
            Element index in ``[0, num_elements)``.

        Returns
        -------
        int
            Index of the root element of ``x``'s component.
        """
        parent = self._parent
        root = x
        while parent[root] != root:
            root = parent[root]
        # Second pass: path compression.
        while parent[x] != root:
            parent[x], x = root, parent[x]
        return root

    def union(self, a: int, b: int) -> int:
        """Merge the components containing ``a`` and ``b`` (union by rank).

        Parameters
        ----------
        a, b : int
            Element indices (need not be roots).

        Returns
        -------
        int
            The root of the resulting component.  If ``a`` and ``b`` were
            already in the same component, that component's root is returned
            unchanged and ``num_components`` does not change.

        Notes
        -----
        The caller is expected to use the returned root as the key for any
        per-component bookkeeping it maintains outside this class (e.g. the
        internal difference ``Int(C)`` in
        :mod:`segmentation.felzenszwalb`), because union by rank means the
        surviving root is *not* necessarily ``find(a)``.
        """
        root_a = self.find(a)
        root_b = self.find(b)
        if root_a == root_b:
            return root_a

        rank = self._rank
        # Attach the shallower tree under the deeper one so the height only
        # grows when both trees have equal rank -> height stays O(log n).
        if rank[root_a] < rank[root_b]:
            root_a, root_b = root_b, root_a
        self._parent[root_b] = root_a
        self._size[root_a] += self._size[root_b]
        if rank[root_a] == rank[root_b]:
            rank[root_a] += 1
        self._num_components -= 1
        return root_a

    def connected(self, a: int, b: int) -> bool:
        """Return ``True`` iff ``a`` and ``b`` currently belong to one component."""
        return self.find(a) == self.find(b)

    def size_of(self, x: int) -> int:
        """Return ``|C|``, the number of elements in the component containing ``x``."""
        return self._size[self.find(x)]

    def size_of_root(self, root: int) -> int:
        """Return ``|C|`` for a *known root*, skipping the ``find`` call.

        The Felzenszwalb-Huttenlocher inner loop already holds both roots when it
        evaluates the merge predicate, so re-running ``find`` there would double
        the cost of the hot loop for no benefit.

        Parameters
        ----------
        root : int
            An element that is currently a root.  Passing a non-root returns the
            stale size of a subtree and is a caller error.
        """
        return self._size[root]

    def rank_of_root(self, root: int) -> int:
        """Return the stored rank of a known root (exposed for tests/inspection)."""
        return self._rank[root]

    # ------------------------------------------------------------------
    # bulk / vectorised views
    # ------------------------------------------------------------------

    def parent_array(self) -> np.ndarray:
        """Return a copy of the raw parent pointers.

        Returns
        -------
        numpy.ndarray
            Shape ``(num_elements,)``, dtype ``int32``.  This is the *current*
            (possibly not fully compressed) forest, which is what lets tests
            reason about path compression and tree height.
        """
        return np.asarray(self._parent, dtype=np.int32)

    def flatten(self) -> np.ndarray:
        """Fully compress the forest and return the root of every element.

        Returns
        -------
        numpy.ndarray
            Shape ``(num_elements,)``, dtype ``int32``; entry ``i`` is
            ``find(i)``.

        Notes
        -----
        IMPLEMENTATION NOTE:
            Instead of calling :meth:`find` in a Python loop over all ``n``
            elements, this uses vectorised pointer jumping
            (``parent = parent[parent]`` until it reaches a fixed point).  Each
            pass halves the remaining depth, so it converges in ``O(log depth)``
            NumPy passes -- about 4-5 passes for a real image -- instead of
            ``n`` interpreted iterations.  The compressed pointers are written
            back so subsequent :meth:`find` calls are O(1).
        """
        parent = np.asarray(self._parent, dtype=np.int32)
        while True:
            grandparent = parent[parent]
            if np.array_equal(grandparent, parent):
                break
            parent = grandparent
        self._parent = parent.tolist()
        return parent

    def component_labels(self) -> tuple[np.ndarray, int]:
        """Map root identifiers to a contiguous label range ``0 .. K-1``.

        Returns
        -------
        labels : numpy.ndarray
            Shape ``(num_elements,)``, dtype ``int32``.  ``labels[i]`` is the
            component index of element ``i``.
        num_components : int
            ``K``, the number of distinct components.

        Notes
        -----
        Labels are assigned in order of *first appearance* when scanning the
        elements in index order (i.e. in raster-scan order once the elements are
        pixels), so element 0 always lands in component 0.  This canonical
        ordering makes the labelling depend only on the resulting partition, not
        on which root happened to survive the unions -- two runs that produce the
        same partition therefore produce byte-identical label maps.
        """
        roots = self.flatten()
        unique_roots, first_occurrence, inverse = np.unique(
            roots, return_index=True, return_inverse=True
        )
        # Re-rank the unique roots by the position of their first element.
        appearance_order = np.argsort(first_occurrence)
        rank = np.empty(unique_roots.size, dtype=np.int32)
        rank[appearance_order] = np.arange(unique_roots.size, dtype=np.int32)
        labels = rank[inverse.reshape(-1)]
        return labels.astype(np.int32, copy=False), int(unique_roots.size)

    def component_sizes(self) -> np.ndarray:
        """Return the size of every component, aligned with :meth:`component_labels`.

        Returns
        -------
        numpy.ndarray
            Shape ``(K,)``, dtype ``int64``; entry ``j`` is ``|C_j|`` for the
            component whose label is ``j``.
        """
        labels, num_components = self.component_labels()
        return np.bincount(labels, minlength=num_components).astype(np.int64, copy=False)
