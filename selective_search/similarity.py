"""Phase 4: region-pair similarity measures for Selective Search grouping.

Two papers, two formulations -- kept apart on purpose
-----------------------------------------------------
======================  =======================================================
van de Sande et al.,    ``S(a, b) = S_size(a, b) + S_texture(a, b)``
ICCV 2011, Section 3.1  (no colour term, no fill term)
IJCV 2013, Section 3.2  ``s = a1 s_colour + a2 s_texture + a3 s_size
Uijlings et al.               + a4 s_fill``, ``a_i in {0, 1}``   (eq. (6))
======================  =======================================================

Both use histogram intersection for the histogram-based terms, but they do *not*
use the same texture descriptor (see :mod:`selective_search.texture_hist`), so a
strategy carries its paper version and this module refuses to evaluate an ICCV
strategy on an IJCV descriptor.  See :class:`SimilarityStrategy`.

The IJCV 2013 definitions, quoted
---------------------------------
* eq. (1) ``s_colour(r_i, r_j) = sum_k min(c_i^k, c_j^k)``
* eq. (3) ``s_texture(r_i, r_j) = sum_k min(t_i^k, t_j^k)``
* eq. (4) ``s_size(r_i, r_j) = 1 - (size(r_i) + size(r_j)) / size(im)``
* eq. (5) ``fill(r_i, r_j) = 1 - (size(BB_ij) - size(r_i) - size(r_i)) / size(im)``
* eq. (6) ``s(r_i, r_j) = a1 s_colour + a2 s_texture + a3 s_size + a4 s_fill``,
  "where ai in {0, 1} denotes if the similarity measure is used or not.  As we
  aim to diversify our strategies, we do not consider any weighted similarities."

IMPLEMENTATION NOTE (typo in eq. (5)):
    As printed, eq. (5) subtracts ``size(r_i)`` **twice** and never subtracts
    ``size(r_j)``.  The surrounding sentence defines the quantity as "the
    fraction of the image contained in BB_ij which is not covered by the regions
    of ri and rj", so the intended second term is ``size(r_j)``; that is what is
    implemented, and :func:`fill_similarity` documents it again at the point of
    use.  Nothing else in the paper depends on the printed form.

No pixels are touched
---------------------
Every term reads only per-region summaries (two histograms, one size, one
bounding box).  That is the whole reason Phase 3 stores descriptors on the
region and Phase 5 can afford to call this function once per adjacent pair and
again after every merge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from selective_search.region import Region

__all__ = [
    "SimilarityStrategy",
    "IJCV2013_ALL",
    "IJCV2013_TEXTURE_SIZE_FILL",
    "ICCV2011",
    "PAPERS",
    "histogram_intersection",
    "color_similarity",
    "texture_similarity",
    "size_similarity",
    "fill_similarity",
    "similarity",
    "similarity_unchecked",
    "validate_similarity_inputs",
]

#: The two supported formulations.
PAPERS: tuple[str, ...] = ("ijcv2013", "iccv2011")

#: Texture-descriptor lengths each formulation expects, for the 1- and
#: 3-channel colour spaces the papers use (all eight of IJCV 2013's spaces are
#: either single-channel or three-channel):
#:
#: * IJCV 2013: ``C * 8 orientations * 10 bins`` -> 80 or 240
#: * ICCV 2011: ``C * 8 directions`` (one accumulated magnitude each) -> 8 or 24
_TEXTURE_DIMENSIONS: dict[str, tuple[int, ...]] = {
    "ijcv2013": (80, 240),
    "iccv2011": (8, 24),
}


@dataclass(frozen=True)
class SimilarityStrategy:
    """Which similarity terms are active, and which paper's formulation is meant.

    A "strategy" in the Selective Search sense is one point of the
    diversification space (IJCV 2013, Section 3.2: colour space x similarity
    subset x starting regions).  Phase 4 owns only the similarity-subset axis;
    the colour space is chosen in Phase 3 and the segmentation scale in Phase 1.

    Attributes
    ----------
    color, texture, size, fill : bool
        The ``a_i in {0, 1}`` of eq. (6).  At least one must be enabled.
    paper : str
        ``"ijcv2013"`` or ``"iccv2011"``.  Selects which formulation is being
        reproduced and therefore which texture descriptor is admissible.

    Notes
    -----
    Frozen and hashable, so Phase 5 can key caches on a strategy.
    """

    color: bool = True
    texture: bool = True
    size: bool = True
    fill: bool = True
    paper: str = "ijcv2013"

    def __post_init__(self) -> None:
        if self.paper not in PAPERS:
            raise ValueError(f"paper must be one of {PAPERS}, got {self.paper!r}")
        if not any((self.color, self.texture, self.size, self.fill)):
            raise ValueError("at least one similarity term must be enabled")
        iccv_terms = (self.texture, self.size) == (True, True) and not (self.color or self.fill)
        if self.paper == "iccv2011" and not iccv_terms:
            # ICCV 2011 Section 3.1 states one fixed combination, not a family.
            raise ValueError(
                "the ICCV 2011 formulation is exactly S = S_size + S_texture; "
                "colour and fill terms do not exist there. Use paper='ijcv2013' "
                "to select arbitrary subsets (IJCV 2013 eq. (6))."
            )

    @property
    def active_terms(self) -> tuple[str, ...]:
        """Names of the enabled terms, in the paper's eq. (6) order."""
        names = ("color", "texture", "size", "fill")
        flags = (self.color, self.texture, self.size, self.fill)
        return tuple(name for name, enabled in zip(names, flags) if enabled)

    @property
    def maximum(self) -> float:
        """Upper bound of the combined similarity: one per active term.

        Each term lies in ``[0, 1]``, and eq. (6) sums them **unweighted**, so a
        four-term strategy ranges over ``[0, 4]`` -- not ``[0, 1]``.  Only the
        ordering of the sum matters to the grouping algorithm.
        """
        return float(len(self.active_terms))

    def expected_texture_dimensions(self) -> tuple[int, ...]:
        """Texture-descriptor lengths this formulation admits (see module notes)."""
        return _TEXTURE_DIMENSIONS[self.paper]


#: IJCV 2013 with all four terms -- the paper's own best-performing combination
#: (Section 5.1.2: "The best combination is as many diverse sources as possible").
IJCV2013_ALL = SimilarityStrategy(color=True, texture=True, size=True, fill=True)

#: IJCV 2013 without colour; matches the released ``SSSimTextureSizeFill``.
IJCV2013_TEXTURE_SIZE_FILL = SimilarityStrategy(color=False, texture=True, size=True, fill=True)

#: ICCV 2011, Section 3.1: ``S(a, b) = S_size(a, b) + S_texture(a, b)``.
#:
#: IMPLEMENTATION NOTE:
#:     Evaluating this strategy requires an ICCV-style texture descriptor
#:     ("aggregate the gradient magnitude in 8 directions over a region", i.e.
#:     ``C * 8`` dimensions).  Phase 3 only produces the IJCV 2013 240-d
#:     descriptor, so this strategy raises a descriptive error on Phase 3
#:     regions instead of silently reinterpreting them.  The similarity maths
#:     itself is complete and works as soon as such a descriptor exists.
ICCV2011 = SimilarityStrategy(color=False, texture=True, size=True, fill=False, paper="iccv2011")


def histogram_intersection(histogram_a: np.ndarray, histogram_b: np.ndarray) -> float:
    """Histogram intersection ``sum_k min(a_k, b_k)``.

    Reference
    ---------
    The kernel of IJCV 2013 eqs. (1) and (3), and of ICCV 2011's texture
    similarity ("the histogram intersection between SIFT-like texture
    measurements").

    Parameters
    ----------
    histogram_a, histogram_b : numpy.ndarray
        Shape ``(D,)``, non-negative, same length.

    Returns
    -------
    float
        ``sum_k min(a_k, b_k)``.  For two L1-normalised histograms this lies in
        ``[0, 1]``: 1 iff they are identical, 0 iff their supports are disjoint.

    Complexity
    ----------
    ``O(D)``.

    IMPLEMENTATION NOTE:
        Defined here rather than in Phase 3's
        :mod:`selective_search.histogram` because it is a *similarity*, not a
        histogram construction step -- Phase 3 has no such helper to reuse.
    """
    if histogram_a.shape != histogram_b.shape:
        raise ValueError(
            f"histogram shapes disagree: {histogram_a.shape} vs {histogram_b.shape}"
        )
    return float(np.minimum(histogram_a, histogram_b).sum())


def color_similarity(region_a: Region, region_b: Region) -> float:
    """Colour similarity of two regions (IJCV 2013 only).

    Reference
    ---------
    Uijlings et al., IJCV 2013, Section 3.2, eq. (1)::

        s_colour(r_i, r_j) = sum_{k=1}^{n} min(c_i^k, c_j^k)

    with ``C_i`` the L1-normalised 25-bins-per-channel colour histogram
    (``n = 75`` for three channels).

    IMPLEMENTATION NOTE:
        There is no colour term in ICCV 2011: that paper's similarity is
        ``S = S_size + S_texture`` and colour enters only through the choice of
        colour space.

    Parameters
    ----------
    region_a, region_b : Region
        Both must carry a ``color_hist`` of equal length (Phase 3).

    Returns
    -------
    float
        In ``[0, 1]`` for L1-normalised histograms.  Larger means more similar.

    Complexity
    ----------
    ``O(D_color)``; no pixel access.
    """
    if region_a.color_hist is None or region_b.color_hist is None:
        missing = [r.id for r in (region_a, region_b) if r.color_hist is None]
        raise ValueError(
            f"regions {missing} have no colour histogram; run "
            "selective_search.color_hist.attach_color_histograms first"
        )
    return histogram_intersection(region_a.color_hist, region_b.color_hist)


def texture_similarity(region_a: Region, region_b: Region) -> float:
    """Texture similarity of two regions.

    Reference
    ---------
    * Uijlings et al., IJCV 2013, Section 3.2, eq. (3)::

          s_texture(r_i, r_j) = sum_{k=1}^{n} min(t_i^k, t_j^k)

      over the L1-normalised 240-d descriptor (8 oriented Gaussian-derivative
      responses x 10 bins x 3 channels).
    * van de Sande et al., ICCV 2011, Section 3.1 uses the same histogram
      intersection but over a different descriptor (8 accumulated gradient
      magnitudes per channel, 24-d).

    The formula is identical in both papers; only the descriptor differs, which
    is why the descriptor check lives in :func:`similarity` /
    :func:`validate_similarity_inputs` rather than here.

    Parameters
    ----------
    region_a, region_b : Region
        Both must carry a ``texture_hist`` of equal length.

    Returns
    -------
    float
        In ``[0, 1]`` for L1-normalised histograms.  Larger means more similar.

    Complexity
    ----------
    ``O(D_texture)``; no pixel access.
    """
    if region_a.texture_hist is None or region_b.texture_hist is None:
        missing = [r.id for r in (region_a, region_b) if r.texture_hist is None]
        raise ValueError(
            f"regions {missing} have no texture histogram; run "
            "selective_search.texture_hist.attach_texture_histograms first"
        )
    return histogram_intersection(region_a.texture_hist, region_b.texture_hist)


def size_similarity(region_a: Region, region_b: Region, image_area: int) -> float:
    """Size similarity: small regions are preferred for early merging.

    Reference
    ---------
    Uijlings et al., IJCV 2013, Section 3.2, eq. (4)::

        s_size(r_i, r_j) = 1 - (size(r_i) + size(r_j)) / size(im)

    confirmed verbatim by the released reference code, ``SSSimSize.m``::

        similarity = (blobStruct.imSize - blobStruct.size(a) - blobStruct.size(b))
                   ./ blobStruct.imSize;

    IMPLEMENTATION NOTE (ICCV 2011 wording):
        ICCV 2011, Section 3.1 gives no equation and describes the term as "the
        fraction of the image that the segment a and b jointly occupy", which
        read literally is ``(size(a) + size(b)) / size(im)`` -- the *complement*
        of the formula above.  That literal reading contradicts the very next
        sentence of the same paragraph ("This measure encourages small regions to
        merge early and prevents a single region from gobbling up all others"),
        which only holds if larger values mean *smaller* pairs.  IJCV 2013 later
        writes the complement explicitly, and the authors' own ``SSSimSize.m``
        computes the complement, so both formulations use the equation above and
        the ICCV phrasing is treated as loose wording, not as a second formula.

    Parameters
    ----------
    region_a, region_b : Region
    image_area : int
        ``size(im)``, the image area in pixels (``H * W``).

    Returns
    -------
    float
        In ``[0, 1]`` for disjoint regions of one image, where
        ``size(r_i) + size(r_j) <= size(im)``.  **Larger means more similar**,
        and because the term shrinks as regions grow, small neighbouring regions
        are merged first -- which keeps regions of comparable size throughout the
        hierarchy and yields object locations at all scales.

    Complexity
    ----------
    ``O(1)``.
    """
    if image_area <= 0:
        raise ValueError(f"image_area must be positive, got {image_area}")
    return 1.0 - (region_a.size + region_b.size) / image_area


def fill_similarity(region_a: Region, region_b: Region, image_area: int) -> float:
    """Fill similarity: how snugly two regions sit inside their joint box.

    Reference
    ---------
    Uijlings et al., IJCV 2013, Section 3.2, eq. (5).  With ``BB_ij`` "the tight
    bounding box around r_i and r_j", the term is "the fraction of the image
    contained in BB_ij which is not covered by the regions of ri and rj",
    subtracted from one::

        s_fill(r_i, r_j) = 1 - (size(BB_ij) - size(r_i) - size(r_j)) / size(im)

    IMPLEMENTATION NOTE:
        Equation (5) as printed subtracts ``size(r_i)`` twice and omits
        ``size(r_j)``.  The prose definition quoted above, and the symmetry the
        measure obviously needs, identify that as a typo; the symmetric form is
        implemented.

    IMPLEMENTATION NOTE (coordinates):
        ``size(BB_ij)`` is computed with this project's half-open boxes
        (:class:`selective_search.region.BBox`, ``[x1, y1, x2, y2)``), where the
        area is simply ``(x2 - x1) * (y2 - y1)``.  The reference's ``BoxSize.m``
        uses inclusive boxes and therefore needs ``rowEnd - rowBegin + 1``; the
        two agree numerically, but the ``+1`` must not be carried over here.

    Parameters
    ----------
    region_a, region_b : Region
    image_area : int
        ``size(im)`` in pixels.

    Returns
    -------
    float
        In ``[0, 1]``: 1.0 when the two regions together fill their joint box
        exactly (nothing left uncovered), falling towards 0 as the joint box
        grows emptier -- e.g. two small regions in opposite corners of the image.
        Larger means more similar.

    Complexity
    ----------
    ``O(1)`` -- only the two boxes and sizes, never the pixels.
    """
    if image_area <= 0:
        raise ValueError(f"image_area must be positive, got {image_area}")
    joint_box_area = region_a.bbox.union(region_b.bbox).area
    uncovered = joint_box_area - region_a.size - region_b.size
    return 1.0 - uncovered / image_area


def similarity_unchecked(
    region_a: Region,
    region_b: Region,
    image_area: int,
    strategy: SimilarityStrategy = IJCV2013_ALL,
) -> float:
    """Combined similarity, without input validation (Phase 5 hot path).

    Reference
    ---------
    IJCV 2013 eq. (6) -- an *unweighted* sum of the enabled terms -- or the
    ICCV 2011 sum ``S_size + S_texture``, depending on ``strategy.paper``.  No
    learned or hand-tuned weights exist in either paper: "we do not consider any
    weighted similarities".

    Use :func:`similarity` for a checked single call, or call
    :func:`validate_similarity_inputs` once over the region set and then use this
    inside the grouping loop.

    Returns
    -------
    float
        In ``[0, strategy.maximum]``; see :attr:`SimilarityStrategy.maximum`.

    Complexity
    ----------
    ``O(D_color + D_texture)`` plus ``O(1)`` geometry.  Touches no pixels and no
    label map.
    """
    total = 0.0
    if strategy.color:
        total += color_similarity(region_a, region_b)
    if strategy.texture:
        total += texture_similarity(region_a, region_b)
    if strategy.size:
        total += size_similarity(region_a, region_b, image_area)
    if strategy.fill:
        total += fill_similarity(region_a, region_b, image_area)
    return total


def similarity(
    region_a: Region,
    region_b: Region,
    image_area: int,
    strategy: SimilarityStrategy = IJCV2013_ALL,
) -> float:
    """Combined similarity of two regions, with the preconditions checked.

    Reference
    ---------
    IJCV 2013 eq. (6) / ICCV 2011 Section 3.1; see :func:`similarity_unchecked`.

    Parameters
    ----------
    region_a, region_b : Region
        Distinct regions of the same image, carrying the descriptors the
        strategy needs.
    image_area : int
        ``size(im) = H * W``.
    strategy : SimilarityStrategy
        Which terms to sum and which paper is being reproduced.

    Returns
    -------
    float
        In ``[0, strategy.maximum]`` -- 4 active terms means the sum ranges over
        ``[0, 4]``, not ``[0, 1]``.

    Complexity
    ----------
    ``O(D_color + D_texture)``.
    """
    validate_similarity_inputs([region_a, region_b], image_area, strategy)
    return similarity_unchecked(region_a, region_b, image_area, strategy)


def validate_similarity_inputs(
    regions: "list[Region] | dict[int, Region]",
    image_area: int,
    strategy: SimilarityStrategy = IJCV2013_ALL,
) -> None:
    """Check that a set of regions can be fed to ``strategy``, once instead of per pair.

    Verifies, for every region:

    * ``size > 0`` and ``size <= image_area``;
    * the descriptors the strategy needs are present, finite, non-negative, and
      L1-normalised to 1 (the histogram-intersection range ``[0, 1]`` depends on
      it, and IJCV 2013 states both descriptors are L1-normalised);
    * all colour histograms share one length, and all texture histograms share
      one length;
    * the texture length is one the strategy's paper admits -- this is what stops
      an IJCV 2013 240-d descriptor from being silently reinterpreted as the
      ICCV 2011 24-d one.

    Parameters
    ----------
    regions : list[Region] or dict[int, Region]
    image_area : int
    strategy : SimilarityStrategy

    Raises
    ------
    ValueError
        With a message naming the offending region and property.

    Complexity
    ----------
    ``O(R * (D_color + D_texture))``.  Call it once per image in Phase 5, not per
    merge.
    """
    if image_area <= 0:
        raise ValueError(f"image_area must be positive, got {image_area}")
    region_list = list(regions.values()) if isinstance(regions, dict) else list(regions)
    if not region_list:
        raise ValueError("no regions given")

    color_dimension: int | None = None
    texture_dimension: int | None = None
    for region in region_list:
        if region.size <= 0:
            raise ValueError(f"region {region.id} has non-positive size {region.size}")
        if region.size > image_area:
            raise ValueError(
                f"region {region.id} has size {region.size} > image_area {image_area}"
            )
        if strategy.color:
            color_dimension = _check_histogram(region, "color_hist", color_dimension)
        if strategy.texture:
            texture_dimension = _check_histogram(region, "texture_hist", texture_dimension)

    if strategy.texture and texture_dimension not in strategy.expected_texture_dimensions():
        raise ValueError(
            f"texture descriptor of length {texture_dimension} is not a "
            f"{strategy.paper} descriptor (expected one of "
            f"{strategy.expected_texture_dimensions()}). "
            "The ICCV 2011 formulation needs 8 accumulated gradient magnitudes per "
            "channel (24-d for 3 channels); the IJCV 2013 one needs 8 orientations "
            "x 10 bins per channel (240-d). Phase 3 currently produces only the "
            "IJCV 2013 descriptor, so ICCV 2011 strategies cannot be evaluated yet."
        )


def _check_histogram(region: Region, attribute: str, expected_dimension: int | None) -> int:
    """Validate one descriptor of one region; return its length for cross-checking."""
    histogram = getattr(region, attribute)
    if histogram is None:
        raise ValueError(
            f"region {region.id} has no {attribute}; attach the Phase 3 descriptors first"
        )
    if histogram.ndim != 1:
        raise ValueError(
            f"region {region.id}: {attribute} must be 1-D, got shape {histogram.shape}"
        )
    if expected_dimension is not None and histogram.shape[0] != expected_dimension:
        raise ValueError(
            f"region {region.id}: {attribute} has length {histogram.shape[0]}, "
            f"but other regions have {expected_dimension}"
        )
    if not np.all(np.isfinite(histogram)):
        raise ValueError(f"region {region.id}: {attribute} contains non-finite entries")
    if np.any(histogram < 0.0):
        raise ValueError(f"region {region.id}: {attribute} contains negative entries")
    total = float(histogram.sum())
    if abs(total - 1.0) > 1e-4:
        raise ValueError(
            f"region {region.id}: {attribute} is not L1-normalised (sums to {total:.6f}); "
            "histogram intersection is only bounded by 1 for normalised histograms"
        )
    return int(histogram.shape[0])
