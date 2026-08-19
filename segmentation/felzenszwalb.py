"""Felzenszwalb-Huttenlocher graph-based image segmentation.

Reference
---------
P. F. Felzenszwalb and D. P. Huttenlocher, "Efficient Graph-Based Image
Segmentation", IJCV 59(2):167-181, 2004.

Mathematical definition
-----------------------
For a component ``C`` of the graph ``G = (V, E)`` the paper defines
(equation numbers are the paper's own):

    Int(C)          = max_{e in MST(C, E)} w(e)                            (1)
    Dif(C1, C2)     = min_{vi in C1, vj in C2, (vi,vj) in E} w(vi, vj)     (2)
                      (= +inf if no edge connects C1 and C2)
    D(C1, C2)       = true  iff  Dif(C1, C2) > MInt(C1, C2)                (3)
    MInt(C1, C2)    = min(Int(C1) + tau(C1), Int(C2) + tau(C2))            (4)
    tau(C)          = k / |C|                                              (5)

``D`` is the "there is evidence for a boundary" predicate; two components are
merged exactly when ``D`` is false.  Note the paper's own emphasis: "k is not a
minimum component size" -- ``tau`` only makes the evidence requirement stricter
for small components, so this is *not* a fixed colour threshold.

Algorithm 1 of the paper (a Kruskal-style sweep):

    0. Sort E into pi = (o_1, ..., o_m) by non-decreasing edge weight.
    1. Start with S^0 where each vertex v_i is in its own component.
    2. Repeat step 3 for q = 1, ..., m.
    3. Let o_q = (v_i, v_j).  If  C_i^{q-1} != C_j^{q-1}  and
       w(o_q) <= MInt(C_i^{q-1}, C_j^{q-1})  then merge the two components,
       otherwise S^q = S^{q-1}.
    4. Return S = S^m.

Section 4.1 notes that ``Int`` can be maintained in constant time per merge,
"as the maximum weight edge in the MST of a component is simply the edge causing
the merge" -- which is what makes the single assignment ``Int(C_new) = w(o_q)``
below correct (it relies on the edges being processed in non-decreasing order).

Colour images
-------------
Section 5 gives two options, both implemented here and selected by
``color_handling``:

* ``"per_channel_intersection"`` -- the paper's default: "For color images we run
  the algorithm three times, once for each of the red, green and blue color
  planes, and then intersect these three sets of components.  Specifically, we
  put two neighboring pixels in the same component when they appear in the same
  component in all three of the color plane segmentations."
* ``"single_graph"`` -- the paper's stated alternative: "Alternatively one could
  run the algorithm just once on a graph where the edge weights measure the
  distance between pixels in some color space, however experimentally we
  obtained better results by intersecting the segmentations for each color
  plane."

IMPLEMENTATION NOTE:
    The default here is ``"single_graph"``, i.e. the paper's *alternative*, not
    the paper text's own preference.  The evidence for that choice:

    * The authors' released implementation (``segment.zip`` v1.0, GPL, from
      http://cs.brown.edu/people/pfelzens/segment/) does **not** intersect
      per-plane segmentations.  ``segment-image.h`` smooths R, G and B
      separately and then builds a single graph whose weights are
      ``diff() = sqrt((dR)^2 + (dG)^2 + (dB)^2)``.  The paper's own preferred
      variant is therefore not what the distributed code does.
    * Uijlings et al. (IJCV 2013, Section 3.2) describe [13] as "the fastest,
      publicly available algorithm that yields high quality starting locations",
      and van de Sande et al. (ICCV 2011, Section 3.1) "use the fast method of
      [10] as our starting point".  Neither paper specifies how colour channels
      are combined inside [13]; both indicate they used the publicly available
      implementation, which is the single-graph variant.
    * What the Selective Search papers *do* specify about colour is a different
      question -- which colour *space* the segmentation runs in: "we always
      perform each segmentation in a single colour space, including the initial
      segmentation of [10]" (ICCV 2011, Section 3.2); "both the initial grouping
      algorithm of [13] and our subsequent grouping algorithm are performed in
      this colour space" (IJCV 2013, Section 3.2).  That is orthogonal to
      ``color_handling`` and is handled by the colour-space conversion that
      Phase 3 will add.

    Both modes are implemented and selected by configuration:
    ``configs/segmentation_fh_paper.yaml`` uses the paper text's
    ``per_channel_intersection``; ``configs/segmentation.yaml`` (the Selective
    Search pipeline) uses ``single_graph``.

Parameter provenance
--------------------
Every knob below is traceable to exactly one source.  "Paper" = the IJCV 2004
text; "reference" = the authors' released ``segment.zip`` v1.0; "project" = a
decision made here because neither source specifies it.

    sigma = 0.8               paper, Section 5
    k = 150 / 300             paper, Section 5 (Selective Search uses 50-300)
    connectivity = 8          paper, Section 5
    w = |I(p_i) - I(p_j)|     paper, Section 5 (Euclidean over channels for colour)
    Algorithm 1 + eqs. 1-5    paper, Sections 3.1 and 4
    union by rank + path
      compression             paper, Section 4.1
    color_handling            paper describes BOTH; the two options disagree,
                              see the IMPLEMENTATION NOTE above
    min_size                  reference only -- NOT part of Algorithm 1
    truncate = 4.0            reference (``filter.h``: ceil(sigma * 4) + 1)
    border_mode = "edge"      reference (``convolve.h``: clamped indexing)
    stable sort               project (the paper's Lemma 2 makes any
                              non-decreasing order equivalent; stability only
                              pins down reproducibility)
    label numbering           project (first-appearance order, see
                              :meth:`DisjointSetForest.component_labels`)

Data-flow summary
-----------------
    image            (H, W, 3) dense float array
      -> smoothing   (H, W, 3) dense float array
      -> graph       edge list: src (E,), dst (E,), weight (E,)
      -> union-find  forest over H*W elements  (not image-shaped)
      -> label map   (H, W) int32, values in 0 .. R-1
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from segmentation.gaussian import gaussian_blur
from segmentation.graph import PixelGraph, build_pixel_graph
from segmentation.union_find import DisjointSetForest

__all__ = [
    "SegmentationResult",
    "COLOR_HANDLING_MODES",
    "segment_graph",
    "enforce_minimum_component_size",
    "segment_image",
]

logger = logging.getLogger(__name__)

#: Supported ways of turning a multi-channel image into components (Section 5).
COLOR_HANDLING_MODES: tuple[str, ...] = ("single_graph", "per_channel_intersection")


@dataclass(frozen=True)
class SegmentationResult:
    """Output of :func:`segment_image`, plus the numbers needed to trace the flow.

    Attributes
    ----------
    label_map : numpy.ndarray
        Shape ``(H, W)``, dtype ``int32``.  Values are exactly ``0 .. R-1``.
    num_components : int
        ``R``, the number of initial regions handed to Selective Search.
    num_nodes : int
        ``H * W`` graph vertices.
    num_edges : int
        ``E`` graph edges.
    params : dict
        The parameters the segmentation was run with (for reproducibility).
    timings : dict
        Wall-clock seconds per stage: ``smoothing``, ``graph``, ``segment``,
        ``min_size``, ``relabel``, ``total``.
    """

    label_map: np.ndarray
    num_components: int
    num_nodes: int
    num_edges: int
    params: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def shape(self) -> tuple[int, int]:
        """Shape of the label map, ``(H, W)``."""
        height, width = self.label_map.shape
        return int(height), int(width)

    def component_sizes(self) -> np.ndarray:
        """Return the pixel count of every component.

        Returns
        -------
        numpy.ndarray
            Shape ``(R,)``, dtype int64; entry ``j`` is ``|C_j|``.
        """
        return np.bincount(
            self.label_map.reshape(-1), minlength=self.num_components
        ).astype(np.int64, copy=False)

    def describe(self) -> str:
        """Return a multi-line shape/size trace of this segmentation."""
        sizes = self.component_sizes()
        return (
            f"label map        : {self.label_map.shape} {self.label_map.dtype}\n"
            f"graph nodes      : {self.num_nodes}\n"
            f"graph edges      : {self.num_edges}\n"
            f"initial regions  : {self.num_components}\n"
            f"region size      : min={int(sizes.min())} "
            f"median={int(np.median(sizes))} max={int(sizes.max())}"
        )


def segment_graph(
    graph: PixelGraph,
    k: float,
    *,
    forest: DisjointSetForest | None = None,
) -> DisjointSetForest:
    """Run Algorithm 1 of Felzenszwalb & Huttenlocher on a weighted graph.

    Reference
    ---------
    Felzenszwalb & Huttenlocher, IJCV 2004, Algorithm 1 with the region
    comparison predicate ``D`` of eq. (3) and ``MInt`` / ``tau`` of eqs. (4)/(5).

    Mathematical definition
    -----------------------
    Edges are visited in non-decreasing weight order; edge ``(v_i, v_j)`` merges
    the two components iff::

        find(v_i) != find(v_j)   and   w <= min(Int(C_i) + k/|C_i|,
                                                Int(C_j) + k/|C_j|)

    After a merge, ``Int(C_new) = w`` (eq. (1) via Lemma 1 / Section 4.1: the
    merging edge is the maximum-weight edge of the merged component's MST,
    because edges arrive in non-decreasing order).

    Parameters
    ----------
    graph : PixelGraph
        Edge-list graph with ``num_nodes`` vertices and ``(E,)`` weight array.
    k : float
        Scale-of-observation constant of eq. (5).  Larger ``k`` prefers larger
        components.  ``k = 0`` reduces the predicate to "merge only zero-weight
        edges".
    forest : DisjointSetForest, optional
        Pre-existing forest to continue from (used by the per-channel
        intersection mode).  Defaults to one singleton component per vertex,
        i.e. Algorithm 1 Step 1.

    Returns
    -------
    DisjointSetForest
        The forest after Step 4; ``forest.num_components`` is the number of
        regions.

    Shape notes
    -----------
    Reads three ``(E,)`` arrays, returns a forest over ``H * W`` elements.  No
    image-shaped array is touched here at all.

    Notes
    -----
    IMPLEMENTATION NOTE:
        ``Int(C)`` is stored in a plain Python list indexed by the component's
        *current root*, not inside :class:`DisjointSetForest`, so that the
        union-find implementation stays a generic reusable data structure.
        After ``union`` returns the surviving root ``r`` we write
        ``int_diff[r] = w``; entries belonging to roots that have been absorbed
        become stale but are never read again, since they are no longer roots.

    IMPLEMENTATION NOTE:
        The sweep is an interpreted loop over ``E`` edges (~7.5e5 for a
        500x375 image with 8-connectivity) because the algorithm is inherently
        sequential -- a merge changes the predicate for later edges.  The arrays
        are converted to Python lists up front, which removes NumPy scalar boxing
        from the hot loop and costs a single vectorised pass.
    """
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")

    if forest is None:
        forest = DisjointSetForest(graph.num_nodes)
    elif forest.num_elements != graph.num_nodes:
        raise ValueError(
            f"forest has {forest.num_elements} elements but graph has {graph.num_nodes} nodes"
        )

    # Step 0: sort E by non-decreasing weight.  A stable sort makes the result
    # reproducible; the paper's Lemma 2 shows any non-decreasing order gives the
    # same segmentation, so stability is for determinism only, not correctness.
    order = np.argsort(graph.weight, kind="stable")
    src = graph.src[order].tolist()
    dst = graph.dst[order].tolist()
    weights = graph.weight[order].tolist()

    # Int(C) per current root; every vertex starts as a singleton with Int = 0
    # (the MST of a single vertex has no edges).
    internal_difference = [0.0] * graph.num_nodes

    find = forest.find
    union = forest.union
    size_of_root = forest.size_of_root

    for edge_weight, node_a, node_b in zip(weights, src, dst):
        root_a = find(node_a)
        root_b = find(node_b)
        if root_a == root_b:
            continue
        # eqs. (4) and (5): MInt(C1, C2) = min(Int(C1) + k/|C1|, Int(C2) + k/|C2|)
        minimum_internal_difference = min(
            internal_difference[root_a] + k / size_of_root(root_a),
            internal_difference[root_b] + k / size_of_root(root_b),
        )
        if edge_weight <= minimum_internal_difference:
            merged_root = union(root_a, root_b)
            internal_difference[merged_root] = edge_weight

    logger.debug(
        "[segment_graph] k=%.1f nodes=%d edges=%d -> components=%d",
        k,
        graph.num_nodes,
        graph.num_edges,
        forest.num_components,
    )
    return forest


def enforce_minimum_component_size(
    graph: PixelGraph,
    forest: DisjointSetForest,
    min_size: int,
) -> DisjointSetForest:
    """Post-process: absorb components smaller than ``min_size`` into a neighbour.

    Reference / status
    ------------------
    IMPLEMENTATION NOTE:
        This step is **not** part of Algorithm 1, and no equation in the paper
        describes it.  Section 5 only remarks that small or thin regions "can be
        eliminated if desired, by removing long thin regions whose color or
        intensity is close to the average of neighboring regions", which is a
        different (shape-aware) criterion that is not implemented here.

        The size-based variant implemented here reproduces the post-processing
        loop of the authors' released implementation (``segment.zip`` v1.0, GPL,
        from http://cs.brown.edu/people/pfelzens/segment/), whose README
        documents the third command-line argument as "min: Minimum component
        size enforced by post-processing" and whose ``segment-image.h`` runs
        exactly this loop over the already weight-sorted edge array after
        ``segment_graph`` returns.

        Callers must therefore treat ``min_size > 0`` as "reference
        implementation behaviour", not as "the paper's algorithm".  Set
        ``min_size = 0`` (the default of :func:`segment_image`) for Algorithm 1
        exactly.

    Mathematical definition
    -----------------------
    Visiting edges again in non-decreasing weight order, merge ``(v_i, v_j)``
    whenever ``find(v_i) != find(v_j)`` and ``min(|C_i|, |C_j|) < min_size``.
    Because the smallest-weight edge incident to a too-small component is
    considered first, a small component is preferentially absorbed by its most
    similar neighbour.  The result is only guaranteed to satisfy
    ``|C| >= min_size`` for every component if the graph is connected and has at
    least ``min_size`` nodes.

    Parameters
    ----------
    graph : PixelGraph
        The same graph used for :func:`segment_graph`.
    forest : DisjointSetForest
        Forest produced by :func:`segment_graph` (modified in place).
    min_size : int
        Minimum number of pixels per component; ``0`` disables the step.

    Returns
    -------
    DisjointSetForest
        The same forest object, for chaining.
    """
    if min_size <= 0:
        return forest

    order = np.argsort(graph.weight, kind="stable")
    src = graph.src[order].tolist()
    dst = graph.dst[order].tolist()

    find = forest.find
    union = forest.union
    size_of_root = forest.size_of_root

    for node_a, node_b in zip(src, dst):
        root_a = find(node_a)
        root_b = find(node_b)
        if root_a == root_b:
            continue
        if size_of_root(root_a) < min_size or size_of_root(root_b) < min_size:
            union(root_a, root_b)

    logger.debug(
        "[min_size] min_size=%d -> components=%d", min_size, forest.num_components
    )
    return forest


def _intersect_channel_segmentations(
    graph: PixelGraph,
    channel_forests: list[DisjointSetForest],
) -> DisjointSetForest:
    """Intersect per-channel segmentations, as described in the paper's Section 5.

    Two *neighbouring* pixels end up in the same component iff they are in the
    same component in every per-channel segmentation.  Working on graph edges
    (rather than on tuples of labels) keeps every resulting component spatially
    connected, which is what "neighboring pixels" in the paper implies.

    Parameters
    ----------
    graph : PixelGraph
        Graph defining the neighbourhood (its weights are irrelevant here).
    channel_forests : list of DisjointSetForest
        One forest per colour channel, all over ``graph.num_nodes`` elements.

    Returns
    -------
    DisjointSetForest
        Forest of the intersected segmentation.

    Notes
    -----
    IMPLEMENTATION NOTE:
        The agreement test is vectorised: each forest is flattened to a
        ``(H*W,)`` root array, and ``roots[src] == roots[dst]`` gives an ``(E,)``
        boolean mask per channel.  Only the ``True`` edges (at most ``H*W - 1``
        of which can actually merge anything) are then walked in Python.
    """
    src = graph.src
    dst = graph.dst
    agreement = np.ones(src.shape[0], dtype=bool)
    for channel_forest in channel_forests:
        roots = channel_forest.flatten()
        agreement &= roots[src] == roots[dst]

    merged = DisjointSetForest(graph.num_nodes)
    agreeing_src = src[agreement].tolist()
    agreeing_dst = dst[agreement].tolist()
    for node_a, node_b in zip(agreeing_src, agreeing_dst):
        merged.union(node_a, node_b)

    logger.debug(
        "[intersect] channels=%d agreeing edges=%d/%d -> components=%d",
        len(channel_forests),
        int(agreement.sum()),
        src.shape[0],
        merged.num_components,
    )
    return merged


def _as_float_image(image: np.ndarray) -> np.ndarray:
    """Convert an input image to float32 on the ``[0, 255]`` intensity scale.

    The paper's ``k`` values (150 for 128x128 COIL images, 300 for 320x240 and
    larger, Section 5) are calibrated for 8-bit intensities, so the whole
    pipeline keeps that scale rather than normalising to ``[0, 1]``.

    Parameters
    ----------
    image : numpy.ndarray
        ``(H, W)`` or ``(H, W, C)``; ``uint8`` or floating point.

    Returns
    -------
    numpy.ndarray
        Same shape, dtype float32.
    """
    array = np.asarray(image)
    if array.ndim not in (2, 3):
        raise ValueError(f"image must have shape (H, W) or (H, W, C), got {array.shape}")
    if array.dtype == np.uint8:
        return array.astype(np.float32)
    if np.issubdtype(array.dtype, np.floating):
        finite = array[np.isfinite(array)]
        if finite.size and float(finite.max()) <= 1.0:
            logger.warning(
                "[input] float image with max value %.3f looks like a [0, 1] image; "
                "k is calibrated for the [0, 255] scale -- multiply by 255 or scale k.",
                float(finite.max()),
            )
        return array.astype(np.float32, copy=False)
    return array.astype(np.float32)


def segment_image(
    image: np.ndarray,
    *,
    sigma: float = 0.8,
    k: float = 300.0,
    min_size: int = 0,
    connectivity: int = 8,
    edge_weight: str = "euclidean",
    color_handling: str = "single_graph",
    truncate: float = 4.0,
    border_mode: str = "edge",
) -> SegmentationResult:
    """Segment an image into initial regions (full Phase 1 pipeline).

    Reference
    ---------
    Felzenszwalb & Huttenlocher, IJCV 2004, Sections 4 and 5.

    Pipeline
    --------
    ``image (H, W, 3)`` -> Gaussian smoothing ``(H, W, 3)`` -> weighted pixel
    graph (``E`` edges) -> union-find merging (Algorithm 1) -> optional
    minimum-size post-processing -> ``label_map (H, W)``.

    Defaults
    --------
    The defaults are the *paper's algorithm only*: ``min_size = 0``, so nothing
    beyond Algorithm 1 runs unless the caller asks for it.  The remaining
    defaults reproduce the authors' released implementation exactly (8-connected
    graph, colour-distance weights on a single graph, ``sigma = 0.8``,
    replicated borders); see the module docstring and
    :mod:`segmentation.gaussian`.  The two intended parameter sets are kept in
    ``configs/segmentation_fh_paper.yaml`` (paper-faithful) and
    ``configs/segmentation.yaml`` (the Selective Search pipeline).

    Parameters
    ----------
    image : numpy.ndarray
        ``(H, W)`` greyscale or ``(H, W, C)`` colour; ``uint8`` or float on the
        ``[0, 255]`` scale.
    sigma : float
        Gaussian smoothing standard deviation (paper: 0.8).  ``0`` disables it.
    k : float
        Scale-of-observation constant of eq. (5) (paper: 150 or 300; Selective
        Search uses 50-300).
    min_size : int
        Minimum region size for the post-processing step.  ``0`` (the default)
        disables it and gives the paper's Algorithm 1 exactly; any positive
        value adds a step that is **not** part of the paper's algorithm (see
        :func:`enforce_minimum_component_size`).
    connectivity : int
        4 or 8 (paper: 8).
    edge_weight : str
        ``"euclidean"`` (paper's ``|I(p_i) - I(p_j)|`` generalised to colour) or
        ``"l1"``.
    color_handling : str
        ``"single_graph"`` or ``"per_channel_intersection"``; see the module
        docstring.  Ignored for single-channel input.
    truncate, border_mode : float, str
        Gaussian kernel truncation and border handling; see
        :func:`segmentation.gaussian.gaussian_blur`.

    Returns
    -------
    SegmentationResult
        Contains the ``(H, W)`` int32 label map with values ``0 .. R-1``, the
        region count ``R``, graph sizes, parameters and per-stage timings.

    Shape notes
    -----------
    ``(H, W, 3)`` uint8 -> ``(H, W)`` int32.  ``num_nodes = H * W``;
    ``num_edges`` follows :func:`segmentation.graph.expected_num_edges`.
    """
    if color_handling not in COLOR_HANDLING_MODES:
        raise ValueError(
            f"color_handling must be one of {COLOR_HANDLING_MODES}, got {color_handling!r}"
        )

    start_total = time.perf_counter()
    array = _as_float_image(image)
    original = np.asarray(image)
    logger.debug("[input] image shape: %s dtype: %s", original.shape, original.dtype)

    start = time.perf_counter()
    smoothed = gaussian_blur(array, sigma, truncate=truncate, border_mode=border_mode)
    time_smoothing = time.perf_counter() - start

    start = time.perf_counter()
    graph = build_pixel_graph(smoothed, connectivity=connectivity, weight=edge_weight)
    time_graph = time.perf_counter() - start
    logger.debug("[graph] %s", graph.describe())

    num_channels = smoothed.shape[2] if smoothed.ndim == 3 else 1
    start = time.perf_counter()
    if num_channels == 1 or color_handling == "single_graph":
        forest = segment_graph(graph, k)
    else:
        # Paper's Section 5: run the algorithm once per colour plane and
        # intersect the resulting sets of components.
        channel_forests = []
        for channel in range(num_channels):
            channel_graph = build_pixel_graph(
                smoothed[:, :, channel], connectivity=connectivity, weight=edge_weight
            )
            channel_forests.append(segment_graph(channel_graph, k))
        forest = _intersect_channel_segmentations(graph, channel_forests)
    time_segment = time.perf_counter() - start
    components_before_min_size = forest.num_components

    start = time.perf_counter()
    enforce_minimum_component_size(graph, forest, min_size)
    time_min_size = time.perf_counter() - start

    start = time.perf_counter()
    labels, num_components = forest.component_labels()
    label_map = labels.reshape(graph.height, graph.width)
    time_relabel = time.perf_counter() - start

    result = SegmentationResult(
        label_map=label_map,
        num_components=num_components,
        num_nodes=graph.num_nodes,
        num_edges=graph.num_edges,
        params={
            "sigma": sigma,
            "k": k,
            "min_size": min_size,
            "connectivity": connectivity,
            "edge_weight": edge_weight,
            "color_handling": color_handling if num_channels > 1 else "single_graph",
            "truncate": truncate,
            "border_mode": border_mode,
            "num_channels": num_channels,
        },
        timings={
            "smoothing": time_smoothing,
            "graph": time_graph,
            "segment": time_segment,
            "min_size": time_min_size,
            "relabel": time_relabel,
            "total": time.perf_counter() - start_total,
        },
    )
    logger.debug(
        "[segmentation] regions: %d (before min_size: %d) label map: %s",
        result.num_components,
        components_before_min_size,
        result.label_map.shape,
    )
    return result
