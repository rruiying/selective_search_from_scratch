"""One-call Selective Search: image -> proposals, wiring Phases 1-6 together.

This is the integration seam the scripts and experiments use, so the ordering of
the six phases is written down exactly once::

    image (H, W, 3)
      -> colour space conversion                              [Phase 3]
      -> Felzenszwalb-Huttenlocher segmentation -> label map  [Phase 1]
      -> regions + region adjacency graph                     [Phase 2]
      -> colour + texture histograms per region               [Phase 3]
      -> greedy hierarchical grouping (similarity of Phase 4) [Phases 4-5]
      -> ranked, deduplicated proposals                       [Phase 6]

Diversification
---------------
:func:`selective_search_proposals` runs **one** strategy (one colour space, one
``k``, one similarity subset).  :func:`selective_search_diversified` runs a grid
of them and combines the results the way IJCV 2013 Section 3.3 does -- which is
what the ``fast`` and ``quality`` presets of ``configs/selective_search.yaml``
describe.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from segmentation.felzenszwalb import segment_image
from selective_search.adjacency import build_adjacency
from selective_search.color_hist import attach_color_histograms
from selective_search.color_space import convert_color_space
from selective_search.hierarchical_grouping import GroupingResult, group_regions
from selective_search.proposals import (
    DiversificationSetting,
    ProposalSet,
    generate_proposals,
)
from selective_search.region import build_regions
from selective_search.similarity import IJCV2013_ALL, SimilarityStrategy
from selective_search.texture_hist import attach_texture_histograms

__all__ = ["SelectiveSearchParameters", "selective_search_hierarchy", "selective_search_proposals",
           "selective_search_diversified"]


@dataclass(frozen=True)
class SelectiveSearchParameters:
    """Everything one Selective Search strategy needs.

    Attributes
    ----------
    color_space : str
        Phase 3 colour space, used for **both** the initial segmentation and the
        grouping -- IJCV 2013 Section 3.2: "we always use a single colour space
        throughout the algorithm".
    k : float
        Felzenszwalb-Huttenlocher scale parameter.
    min_size : int
        Minimum region size (reference-code post-processing; ``demo.m`` sets
        ``minSize = k``, which is what :meth:`from_setting` does).
    sigma : float
        Smoothing, 0.8 in the paper.
    strategy : SimilarityStrategy
        Phase 4 similarity subset.
    """

    color_space: str = "hsv"
    k: float = 100.0
    min_size: int = 100
    sigma: float = 0.8
    strategy: SimilarityStrategy = IJCV2013_ALL

    @classmethod
    def from_setting(cls, setting: DiversificationSetting, sigma: float = 0.8) -> "SelectiveSearchParameters":
        """Build parameters from a diversification grid point.

        ``min_size = k`` follows the reference ``demo.m``: "Note that by default,
        we set minSize = k, and sigma = 0.8".
        """
        return cls(
            color_space=setting.color_space,
            k=setting.k,
            min_size=int(setting.k),
            sigma=sigma,
            strategy=setting.strategy,
        )

    @property
    def identifier(self) -> str:
        """Stable strategy id, e.g. ``"hsv_k100_C+T+S+F"``."""
        initials = "+".join(term[0].upper() for term in self.strategy.active_terms)
        return f"{self.color_space}_k{self.k:g}_{initials}"


def selective_search_hierarchy(
    image: np.ndarray, parameters: SelectiveSearchParameters
) -> GroupingResult:
    """Run Phases 1-5 for one strategy and return the complete hierarchy.

    Parameters
    ----------
    image : numpy.ndarray
        ``(H, W, 3)`` RGB uint8.
    parameters : SelectiveSearchParameters

    Returns
    -------
    GroupingResult
        ``2*N0 - 1`` regions with the merge history.

    Complexity
    ----------
    Dominated by the segmentation (``O(E log E)``) and the descriptor pass
    (``O(H*W*C*O)``); see the individual phase modules.
    """
    color_image = convert_color_space(image, parameters.color_space)
    label_map = segment_image(
        image,
        sigma=parameters.sigma,
        k=parameters.k,
        min_size=parameters.min_size,
        color_handling="single_graph",
    ).label_map

    regions = build_regions(label_map)
    if parameters.strategy.color:
        attach_color_histograms(regions, color_image, label_map)
    if parameters.strategy.texture:
        attach_texture_histograms(regions, color_image, label_map)
    adjacency = build_adjacency(label_map)
    return group_regions(regions, adjacency, int(label_map.size), parameters.strategy)


def selective_search_proposals(
    image: np.ndarray,
    parameters: SelectiveSearchParameters | None = None,
    *,
    seed: int = 0,
    min_box_size: int = 0,
) -> ProposalSet:
    """Image -> ranked, deduplicated proposals for a single strategy."""
    settings = parameters or SelectiveSearchParameters()
    hierarchy = selective_search_hierarchy(image, settings)
    return generate_proposals(
        {settings.identifier: hierarchy}, seed=seed, min_box_size=min_box_size
    )


def selective_search_diversified(
    image: np.ndarray,
    parameters: Sequence[SelectiveSearchParameters],
    *,
    seed: int = 0,
    min_box_size: int = 0,
) -> ProposalSet:
    """Run a grid of strategies and combine their locations.

    Reference
    ---------
    IJCV 2013, Section 3.3: the hypotheses of "several variations of our
    hierarchical grouping algorithm" are concatenated, ranked together with
    ``v = RND * i`` and only then deduplicated -- which is exactly what
    :func:`selective_search.proposals.generate_proposals` does when handed
    several hierarchies at once.

    Parameters
    ----------
    image : numpy.ndarray
    parameters : sequence of SelectiveSearchParameters
        The grid; identifiers must be distinct.
    seed : int
    min_box_size : int
        The reference's ``minBoxWidth`` filter (20 in its VOC protocol).

    Returns
    -------
    ProposalSet
    """
    if not parameters:
        raise ValueError("no strategies given")
    hierarchies = {}
    for setting in parameters:
        if setting.identifier in hierarchies:
            raise ValueError(f"duplicate strategy identifier {setting.identifier!r}")
        hierarchies[setting.identifier] = selective_search_hierarchy(image, setting)
    return generate_proposals(hierarchies, seed=seed, min_box_size=min_box_size)
