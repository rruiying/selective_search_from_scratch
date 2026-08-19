"""Weighted pixel graph construction for graph-based image segmentation.

Reference
---------
P. F. Felzenszwalb and D. P. Huttenlocher, "Efficient Graph-Based Image
Segmentation", IJCV 59(2):167-181, 2004, Section 5 ("Results for Grid Graphs"):

    "we define an undirected graph G = (V, E), where each image pixel p_i has a
     corresponding vertex v_i in V.  The edge set E is constructed by connecting
     pairs of pixels that are neighbors in an 8-connected sense (any other local
     neighborhood could be used).  This yields a graph where m = O(n), so the
     running time of the segmentation algorithm is O(n log n) for n image
     pixels.  We use an edge weight function based on the absolute intensity
     difference between the pixels connected by an edge,

         w(v_i, v_j) = |I(p_i) - I(p_j)|

     where I(p_i) is the intensity of the pixel p_i."

The same section also describes the two ways of handling colour images (three
per-channel segmentations intersected, or a single graph whose weights measure
distance in a colour space); see :mod:`segmentation.felzenszwalb` for both.

Data representation
-------------------
The graph is stored as a *structure of arrays* (an edge list), not as an
adjacency matrix and not as a Python dict of neighbour lists:

    num_nodes : int          H * W
    src       : (E,) int32   first endpoint of each undirected edge
    dst       : (E,) int32   second endpoint
    weight    : (E,) float32 non-negative edge weight

Rationale: the Felzenszwalb-Huttenlocher algorithm only ever needs the edges in
sorted-by-weight order, so an edge list is the natural representation; an
``H*W x H*W`` adjacency matrix would be quadratic and unusable, while a dict of
lists would be ~50x larger in memory and far slower to sort.  A per-edge
:class:`Edge` dataclass view is provided for inspection/teaching, but is *not*
what the algorithm iterates over.

Node indexing convention
------------------------
A pixel at row ``y`` and column ``x`` of an ``(H, W)`` image maps to node index
``y * W + x`` (C-order / row-major raster scan), so ``label_map.reshape(-1)`` and
the node index space agree by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np

__all__ = [
    "Edge",
    "PixelGraph",
    "NEIGHBOR_OFFSETS",
    "EDGE_WEIGHT_FUNCTIONS",
    "build_pixel_graph",
    "expected_num_edges",
]


#: Neighbour offsets ``(dy, dx)`` used to enumerate each undirected edge exactly
#: once.  Only "forward" neighbours (strictly below, or on the same row to the
#: right) are listed: enumerating all 8 neighbours of every pixel would produce
#: every edge twice.
#:
#: * 4-connectivity: right and down.
#: * 8-connectivity: right, down, down-right, down-left (the paper's choice).
NEIGHBOR_OFFSETS: dict[int, tuple[tuple[int, int], ...]] = {
    4: ((0, 1), (1, 0)),
    8: ((0, 1), (1, 0), (1, 1), (1, -1)),
}

#: Names of the supported edge-weight functions (see :func:`build_pixel_graph`).
EDGE_WEIGHT_FUNCTIONS: tuple[str, ...] = ("euclidean", "l1")


@dataclass(frozen=True)
class Edge:
    """A single undirected weighted edge of the pixel graph.

    Attributes
    ----------
    a : int
        Node index of the first endpoint (``y * W + x``).
    b : int
        Node index of the second endpoint.
    weight : float
        Non-negative dissimilarity between the two pixels.

    Notes
    -----
    This dataclass exists for readability, tests and debugging.  The hot path
    uses the parallel NumPy arrays inside :class:`PixelGraph`; materialising
    ``E`` Python objects for a real image (E ~ 7.5e5) would be far too slow.
    """

    a: int
    b: int
    weight: float


@dataclass(frozen=True)
class PixelGraph:
    """Undirected weighted grid graph over the pixels of one image.

    Attributes
    ----------
    height, width : int
        Image dimensions; ``num_nodes == height * width``.
    src, dst : numpy.ndarray
        Shape ``(E,)``, dtype ``int32``.  Endpoints of edge ``e``.  Every
        undirected edge appears exactly once, always with ``src != dst``.
    weight : numpy.ndarray
        Shape ``(E,)``, dtype ``float32``.  Non-negative edge weights.
    connectivity : int
        4 or 8; the local neighbourhood used to build ``E``.
    weight_name : str
        Which weight function produced ``weight`` (see
        :data:`EDGE_WEIGHT_FUNCTIONS`).
    num_channels : int
        Number of image channels the weights were computed from (1 for a
        greyscale/intensity image, 3 for RGB).
    """

    height: int
    width: int
    src: np.ndarray
    dst: np.ndarray
    weight: np.ndarray
    connectivity: int
    weight_name: str
    num_channels: int

    @property
    def num_nodes(self) -> int:
        """Number of graph nodes, i.e. ``H * W`` (``int``)."""
        return self.height * self.width

    @property
    def num_edges(self) -> int:
        """Number of undirected edges ``E`` (``int``)."""
        return int(self.src.shape[0])

    def pixel_to_node(self, y: int, x: int) -> int:
        """Convert pixel coordinates ``(y, x)`` to a node index ``y * W + x``."""
        return y * self.width + x

    def node_to_pixel(self, node: int) -> tuple[int, int]:
        """Convert a node index back to pixel coordinates ``(y, x)``."""
        return divmod(int(node), self.width)

    def edge(self, index: int) -> Edge:
        """Return edge ``index`` as an :class:`Edge` dataclass (inspection helper)."""
        return Edge(int(self.src[index]), int(self.dst[index]), float(self.weight[index]))

    def iter_edges(self) -> Iterator[Edge]:
        """Iterate over all edges as :class:`Edge` objects (inspection helper).

        Yields
        ------
        Edge
            One dataclass per undirected edge, in construction order.
        """
        for a, b, w in zip(self.src.tolist(), self.dst.tolist(), self.weight.tolist()):
            yield Edge(a, b, w)

    def describe(self) -> str:
        """Return a one-line human-readable shape/size summary."""
        return (
            f"PixelGraph(image=({self.height}, {self.width}, {self.num_channels}), "
            f"nodes={self.num_nodes}, edges={self.num_edges}, "
            f"connectivity={self.connectivity}, weight={self.weight_name!r})"
        )


def expected_num_edges(height: int, width: int, connectivity: int = 8) -> int:
    """Closed-form number of edges produced by :func:`build_pixel_graph`.

    Mathematical definition
    -----------------------
    With ``H`` rows and ``W`` columns::

        4-connectivity:  E = H (W - 1) + (H - 1) W
        8-connectivity:  E = H (W - 1) + (H - 1) W + 2 (H - 1)(W - 1)

    The two extra terms are the down-right and down-left diagonals.  Both are
    ``O(H*W)``, matching the paper's ``m = O(n)`` claim.

    Parameters
    ----------
    height, width : int
        Image dimensions.
    connectivity : int
        4 or 8.

    Returns
    -------
    int
        Number of undirected edges.
    """
    if connectivity not in NEIGHBOR_OFFSETS:
        raise ValueError(
            f"connectivity must be one of {sorted(NEIGHBOR_OFFSETS)}, got {connectivity}"
        )
    horizontal = height * max(width - 1, 0)
    vertical = max(height - 1, 0) * width
    total = horizontal + vertical
    if connectivity == 8:
        total += 2 * max(height - 1, 0) * max(width - 1, 0)
    return total


def _edge_weights(values_a: np.ndarray, values_b: np.ndarray, weight: str) -> np.ndarray:
    """Compute per-edge weights from two aligned blocks of pixel values.

    Parameters
    ----------
    values_a, values_b : numpy.ndarray
        Shape ``(h, w, C)``; the pixel values at the two endpoints of every edge
        generated by one neighbour offset.
    weight : str
        ``"euclidean"`` or ``"l1"``.

    Returns
    -------
    numpy.ndarray
        Shape ``(h, w)``, dtype float32.
    """
    difference = values_a - values_b
    if weight == "euclidean":
        # For C == 1 this is exactly the paper's w = |I(p_i) - I(p_j)|.
        # For C == 3 it is the Euclidean distance in the chosen colour space,
        # i.e. the "single graph" alternative described in the paper's Section 5.
        return np.sqrt(np.einsum("ijc,ijc->ij", difference, difference))
    if weight == "l1":
        return np.abs(difference).sum(axis=-1)
    raise ValueError(f"weight must be one of {EDGE_WEIGHT_FUNCTIONS}, got {weight!r}")


def build_pixel_graph(
    image: np.ndarray,
    *,
    connectivity: int = 8,
    weight: str = "euclidean",
) -> PixelGraph:
    """Build the weighted grid graph ``G = (V, E)`` over the pixels of ``image``.

    Reference
    ---------
    Felzenszwalb & Huttenlocher, IJCV 2004, Section 5: one vertex per pixel,
    edges between pixels that are neighbours "in an 8-connected sense", with
    weights given by the (absolute intensity / colour-space) difference between
    the two pixels.

    Mathematical definition
    -----------------------
    ``V = {v_i}`` with one vertex per pixel and, for ``weight="euclidean"``::

        w(v_i, v_j) = || I(p_i) - I(p_j) ||_2      (over the channel axis)

    which reduces to the paper's ``|I(p_i) - I(p_j)|`` for a single channel.

    Parameters
    ----------
    image : numpy.ndarray
        Shape ``(H, W)`` or ``(H, W, C)``.  Expected to be a floating-point
        array already on the intended intensity scale (this project uses
        ``[0, 255]``, because the paper's ``k`` values -- 150, 300 -- are
        calibrated for 8-bit intensities).  Smoothing, if any, must be applied
        by the caller (see :func:`segmentation.gaussian.gaussian_blur`).
    connectivity : int
        4 or 8 (default 8, as in the paper).
    weight : str
        Edge-weight function, one of :data:`EDGE_WEIGHT_FUNCTIONS`.

    Returns
    -------
    PixelGraph
        Edge-list graph with ``num_nodes = H * W`` and ``num_edges`` given by
        :func:`expected_num_edges`.

    Shape notes
    -----------
    ``(H, W, C)`` dense array -> edge list of three ``(E,)`` arrays.  This is the
    first representation change of the whole pipeline: from a dense image to a
    sparse graph.

    Notes
    -----
    IMPLEMENTATION NOTE:
        Edges are built with array slicing (one vectorised block per neighbour
        offset) rather than a per-pixel Python loop.  Each offset contributes a
        contiguous block of edges; blocks are concatenated in the order given by
        :data:`NEIGHBOR_OFFSETS`, so edge ordering is deterministic.
    """
    array = np.asarray(image)
    if array.ndim == 2:
        array = array[:, :, np.newaxis]
    if array.ndim != 3:
        raise ValueError(f"image must have shape (H, W) or (H, W, C), got {array.shape}")
    if not np.issubdtype(array.dtype, np.floating):
        raise TypeError(
            "image must be a floating-point array on the intended intensity scale; "
            f"got dtype {array.dtype}. Convert with numpy.asarray(img, dtype=numpy.float32)."
        )
    if connectivity not in NEIGHBOR_OFFSETS:
        raise ValueError(
            f"connectivity must be one of {sorted(NEIGHBOR_OFFSETS)}, got {connectivity}"
        )
    if weight not in EDGE_WEIGHT_FUNCTIONS:
        raise ValueError(f"weight must be one of {EDGE_WEIGHT_FUNCTIONS}, got {weight!r}")

    height, width, num_channels = array.shape
    node_index = np.arange(height * width, dtype=np.int32).reshape(height, width)

    src_blocks: list[np.ndarray] = []
    dst_blocks: list[np.ndarray] = []
    weight_blocks: list[np.ndarray] = []

    for dy, dx in NEIGHBOR_OFFSETS[connectivity]:
        # Rows/columns of the *source* block for which the shifted neighbour
        # (y + dy, x + dx) still lies inside the image.  All offsets have
        # dy >= 0, so only dx can be negative (the down-left diagonal).
        y_start, y_stop = 0, height - dy
        if dx >= 0:
            x_start, x_stop = 0, width - dx
        else:
            x_start, x_stop = -dx, width
        if y_stop <= y_start or x_stop <= x_start:
            continue  # image too small for this offset

        source_rows = slice(y_start, y_stop)
        source_cols = slice(x_start, x_stop)
        target_rows = slice(y_start + dy, y_stop + dy)
        target_cols = slice(x_start + dx, x_stop + dx)

        src_blocks.append(node_index[source_rows, source_cols].reshape(-1))
        dst_blocks.append(node_index[target_rows, target_cols].reshape(-1))
        weight_blocks.append(
            _edge_weights(
                array[source_rows, source_cols],
                array[target_rows, target_cols],
                weight,
            ).reshape(-1)
        )

    if src_blocks:
        src = np.concatenate(src_blocks).astype(np.int32, copy=False)
        dst = np.concatenate(dst_blocks).astype(np.int32, copy=False)
        weights = np.concatenate(weight_blocks).astype(np.float32, copy=False)
    else:  # 1x1 image: a single node and no edges
        src = np.empty(0, dtype=np.int32)
        dst = np.empty(0, dtype=np.int32)
        weights = np.empty(0, dtype=np.float32)

    return PixelGraph(
        height=height,
        width=width,
        src=src,
        dst=dst,
        weight=weights,
        connectivity=connectivity,
        weight_name=weight,
        num_channels=num_channels,
    )
