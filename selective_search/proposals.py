"""Phase 6: turning completed hierarchies into the final object-proposal set.

This is the endpoint of the core Selective Search proposal generator::

    GroupingResult (Phase 5)
      -> hierarchy Region objects        all 2*N0-1 of them
      -> Proposal objects                bbox + priority + provenance
      -> combined across strategies      concatenation, provenance kept
      -> pseudo-random ranking           v = RND * i        (IJCV 2013 Sec. 3.3)
      -> optional minimum-size filter    (reference code only)
      -> exact-duplicate removal         (BoxRemoveDuplicates.m)
      -> boxes (M, 4)

What becomes a proposal
-----------------------
Every region of the hierarchy, initial regions included.  IJCV 2013, Algorithm 1
ends with "Extract object location boxes L from **all regions in R**", and
van de Sande et al., ICCV 2011, Section 3.1 says "we consider either all segments
throughout the hierarchy (**including initial segments**), or we consider the
tight bounding boxes around these segments".  The released
``Image2HierarchicalGrouping.m`` does exactly that: it takes the merged boxes
(``boxes{i} = boxes{i}(numBlobs+1:end,:)``) and then explicitly re-appends the
initial ones ("% Also save the initial boxes", ``boxes{i} = blobBoxes``).  The
whole-image root is a merged region like any other and is kept -- with the *best*
priority, see below.

Ranking (IJCV 2013, Section 3.3)
--------------------------------
    "Given a grouping strategy j, let r_i^j be the region which is created at
     position i in the hierarchy, where i = 1 represents the top of the hierarchy
     (whose corresponding region covers the complete image).  We now calculate
     the position value v_i^j as RND x i, where RND is a random number in range
     [0, 1].  The final ranking is obtained by ordering the regions using v_i^j."

So the ranking key is a **priority, ordered ascending: lower is better**, and it
is deliberately randomised.  It is *not* a confidence and *not* the merge
similarity -- no classifier exists at this stage.  The reference builds the same
quantity: ``Image2HierarchicalGrouping.m`` assigns
``priority{i} = (size(boxes{i}, 1):-1:1)'`` to the merged regions -- so the last
region created (the root) gets ``i = 1`` -- and gives every initial region the
single worst value ``size(boxes{1}, 1) + 1``; then ``demoPascal2007.m`` does
``priority = priority .* rand(size(priority));`` followed by
``sort(priority, 'ascend')``.

Order of operations
-------------------
``demoPascal2007.m`` ranks first and only then filters and deduplicates::

    priority = priority .* rand(size(priority));
    [priority sortIds] = sort(priority, 'ascend');
    boxes = boxes(sortIds,:);
    ...
    boxes = FilterBoxesWidth(boxes, minBoxWidth);
    boxes = BoxRemoveDuplicates(boxes);

which is what makes "we first rank all the locations ... Only afterwards we
filter out lower ranked duplicates" true: a box proposed by several strategies
keeps its best rank.  :func:`generate_proposals` follows that order exactly.

Not implemented here
--------------------
Running the diversification grid (segmenting and grouping once per colour space,
``k`` and similarity subset) is not this module's job -- proposals consume
hierarchies that already exist.  :class:`DiversificationSetting` and
:func:`diversification_grid` provide the typed interface, and
``configs/selective_search.yaml`` holds the paper's Fast/Quality definitions; the
sweep itself belongs to a later phase / an experiment script.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from detection.bbox import BOX_DTYPE, boxes_from_bboxes, filter_boxes_by_min_size
from detection.duplicate_removal import unique_box_indices
from selective_search.hierarchical_grouping import GroupingResult
from selective_search.region import BBox
from selective_search.similarity import SimilarityStrategy

__all__ = [
    "Proposal",
    "parse_similarity_terms",
    "ProposalSet",
    "DiversificationSetting",
    "diversification_grid",
    "proposals_from_hierarchy",
    "combine_proposal_sets",
    "rank_proposals",
    "generate_proposals",
]


@dataclass(frozen=True)
class Proposal:
    """One candidate object location, with the provenance needed to explain it.

    Attributes
    ----------
    bbox : BBox
        The region's tight box, ``[x1, y1, x2, y2)``.  Taken straight from
        :attr:`selective_search.region.Region.bbox` -- never recomputed from
        pixels.
    priority : float
        Ranking key, **ascending: lower is better**.  Before
        :func:`rank_proposals` this is the integer hierarchy position ``i``;
        afterwards it is ``RND * i`` (IJCV 2013, Section 3.3).
    hierarchy_position : int
        The paper's ``i``: 1 for the region at the top of the hierarchy (the
        whole image), increasing downwards, with every initial region sharing the
        single largest value.
    region_id : int
        Id of the region in its :class:`~selective_search.hierarchical_grouping.GroupingResult`.
    strategy_id : str
        Which grouping run produced it, kept so a combined set stays traceable.
    is_initial_region : bool
        ``True`` for a region of the initial segmentation, ``False`` for one
        created by a merge.
    """

    bbox: BBox
    priority: float
    hierarchy_position: int
    region_id: int
    strategy_id: str
    is_initial_region: bool


@dataclass
class ProposalSet:
    """An ordered collection of :class:`Proposal` objects plus array views.

    The list of dataclasses is the primary representation because the metadata is
    heterogeneous (ints, floats, strings, flags); forcing it all into one numeric
    tensor would lose the strategy names.  The array views exist for the numeric
    parts, which is what evaluation and, later, feature extraction consume.

    Attributes
    ----------
    proposals : list[Proposal]
        In ranked order once :func:`rank_proposals` has run.
    """

    proposals: list[Proposal]

    def __len__(self) -> int:
        return len(self.proposals)

    def __iter__(self) -> Iterator[Proposal]:
        return iter(self.proposals)

    def __getitem__(self, index: int) -> Proposal:
        return self.proposals[index]

    @property
    def boxes(self) -> np.ndarray:
        """Shape ``(M, 4)``, dtype int32 -- the ``[x1, y1, x2, y2)`` windows."""
        return boxes_from_bboxes(proposal.bbox for proposal in self.proposals)

    @property
    def priorities(self) -> np.ndarray:
        """Shape ``(M,)``, dtype float64.  **Ascending: lower ranks better.**

        There is deliberately no ``scores`` array here.  Selective Search
        produces a *ranking*, not a confidence -- the value is ``RND * i``, so a
        larger number means a worse proposal, and calling it a score would invite
        exactly the wrong comparison.  Classifier scores appear in Phase 9.
        """
        return np.asarray([proposal.priority for proposal in self.proposals], dtype=np.float64)

    @property
    def hierarchy_positions(self) -> np.ndarray:
        """Shape ``(M,)``, dtype int64 -- the paper's ``i`` per proposal."""
        return np.asarray(
            [proposal.hierarchy_position for proposal in self.proposals], dtype=np.int64
        )

    @property
    def region_ids(self) -> np.ndarray:
        """Shape ``(M,)``, dtype int64."""
        return np.asarray([proposal.region_id for proposal in self.proposals], dtype=np.int64)

    @property
    def strategy_ids(self) -> tuple[str, ...]:
        """Per-proposal strategy label; a tuple of strings, not a numeric array."""
        return tuple(proposal.strategy_id for proposal in self.proposals)

    def select(self, indices: Iterable[int]) -> "ProposalSet":
        """Return a new set containing the given indices, in the given order."""
        return ProposalSet([self.proposals[int(index)] for index in indices])

    def top_k(self, k: int) -> "ProposalSet":
        """Return the first ``k`` proposals (the best ones once ranked)."""
        if k < 0:
            raise ValueError(f"k must be >= 0, got {k}")
        return ProposalSet(self.proposals[:k])

    def describe(self) -> str:
        """Return a short human-readable summary."""
        if not self.proposals:
            return "proposals: 0"
        strategies = sorted(set(self.strategy_ids))
        initial = sum(1 for proposal in self.proposals if proposal.is_initial_region)
        return (
            f"proposals        : {len(self.proposals)}\n"
            f"  from merges    : {len(self.proposals) - initial}\n"
            f"  initial regions: {initial}\n"
            f"strategies       : {len(strategies)} ({', '.join(strategies[:4])}"
            f"{', ...' if len(strategies) > 4 else ''})"
        )


@dataclass(frozen=True)
class DiversificationSetting:
    """One point of the Selective Search diversification grid.

    Reference
    ---------
    IJCV 2013, Section 3.2 diversifies over three axes -- colour space, similarity
    subset, and the starting regions (the segmentation threshold ``k``) -- and
    Table 4 gives the two published combinations:

    ==========  ======================  ==================  =========  =========
    Version     colour spaces           similarities        k          variants
    ==========  ======================  ==================  =========  =========
    Single      HSV                     C+T+S+F             100        1
    Fast        HSV, Lab                C+T+S+F, T+S+F      50, 100    8
    Quality     HSV, Lab, rgI, H, I     C+T+S+F, T+S+F,     50, 100,   80
                                        F, S                150, 300
    ==========  ======================  ==================  =========  =========

    2*2*2 = 8 and 5*4*4 = 80 match both the table's "# strategies" column and
    ``demoPascal2007.m``, whose "quality" version is obtained by *not* truncating
    ``colorTypes``, ``simFunctionHandles`` and ``ks``.

    Attributes
    ----------
    color_space : str
        A key of :data:`selective_search.color_space.COLOR_SPACES`.
    k : float
        Felzenszwalb-Huttenlocher scale parameter for the initial segmentation.
    strategy : SimilarityStrategy
        The similarity subset (Phase 4).

    Notes
    -----
    This is the *typed interface only*.  Executing a setting -- segmenting,
    describing and grouping -- is not done here: :mod:`selective_search.proposals`
    consumes hierarchies that already exist.
    """

    color_space: str
    k: float
    strategy: SimilarityStrategy

    @property
    def identifier(self) -> str:
        """A stable, human-readable strategy id, e.g. ``"hsv_k50_C+T+S+F"``."""
        initials = "+".join(term[0].upper() for term in self.strategy.active_terms)
        return f"{self.color_space}_k{self.k:g}_{initials}"


def parse_similarity_terms(spec: str) -> SimilarityStrategy:
    """Parse the paper's shorthand for a similarity subset, e.g. ``"C+T+S+F"``.

    Reference
    ---------
    IJCV 2013, Table 3 and Table 4 name the subsets by initials: (C)olour,
    (T)exture, (S)ize, (F)ill.  The published combinations are ``C+T+S+F``,
    ``T+S+F``, ``F`` and ``S``.

    Parameters
    ----------
    spec : str
        Plus-separated initials, case-insensitive; whitespace is ignored.

    Returns
    -------
    SimilarityStrategy
        The IJCV 2013 strategy with exactly those terms enabled.
    """
    letters = {"C": "color", "T": "texture", "S": "size", "F": "fill"}
    terms = {name: False for name in letters.values()}
    for token in spec.replace(" ", "").upper().split("+"):
        if token not in letters:
            raise ValueError(
                f"unknown similarity term {token!r} in {spec!r}; expected letters from "
                f"{sorted(letters)} (C=colour, T=texture, S=size, F=fill)"
            )
        terms[letters[token]] = True
    return SimilarityStrategy(
        color=terms["color"],
        texture=terms["texture"],
        size=terms["size"],
        fill=terms["fill"],
    )


def diversification_grid(
    color_spaces: Sequence[str],
    ks: Sequence[float],
    strategies: Sequence[SimilarityStrategy],
) -> list[DiversificationSetting]:
    """Build the full cross product of the three diversification axes.

    Returns
    -------
    list[DiversificationSetting]
        ``len(color_spaces) * len(ks) * len(strategies)`` settings, ordered by
        ``k``, then colour space, then similarity subset -- the loop order of
        ``demoPascal2007.m``.  Identifiers are unique by construction.
    """
    grid = [
        DiversificationSetting(color_space=color_space, k=k, strategy=strategy)
        for k in ks
        for color_space in color_spaces
        for strategy in strategies
    ]
    identifiers = [setting.identifier for setting in grid]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("diversification grid contains duplicate settings")
    return grid


def proposals_from_hierarchy(
    result: GroupingResult, strategy_id: str = "default"
) -> ProposalSet:
    """Convert every region of one hierarchy into a :class:`Proposal`.

    Reference
    ---------
    IJCV 2013 Algorithm 1 ("all regions in R") and Section 3.3 for the position
    ``i``; ``Image2HierarchicalGrouping.m`` for the concrete priorities.

    Position rule
    -------------
    With ``m = N0 - 1`` merges, the region created by merge number ``c``
    (``c = 1..m`` in creation order) gets::

        i = m - c + 1        so the last merge -- the root -- gets i = 1

    and every initial region gets the single worst value ``i = m + 1``.  This
    reproduces ``priority{i} = (nMerged:-1:1)'`` followed by the initial regions
    at ``nMerged + 1``.

    Parameters
    ----------
    result : GroupingResult
        A completed Phase 5 hierarchy.
    strategy_id : str
        Provenance label carried by every proposal of this hierarchy.

    Returns
    -------
    ProposalSet
        ``2*N0 - 1`` proposals: the merged regions in creation order first (root
        last within that block), then the initial regions in increasing id order
        -- the reference's concatenation order.  ``priority`` is the integer
        position ``i``; :func:`rank_proposals` applies the randomisation.

    Shape notes
    -----------
    ``GroupingResult`` with ``2*N0-1`` regions -> ``M = 2*N0-1`` proposals ->
    ``(M, 4)`` boxes.  Boxes are read from ``Region.bbox``; no pixel is touched.

    Complexity
    ----------
    ``O(number of generated regions)``.
    """
    if not strategy_id:
        raise ValueError("strategy_id must be a non-empty string")
    num_merges = result.num_merges
    proposals: list[Proposal] = []

    for creation_index, record in enumerate(result.merge_history, start=1):
        position = num_merges - creation_index + 1
        region = result.all_regions[record.new_id]
        proposals.append(
            Proposal(
                bbox=region.bbox,
                priority=float(position),
                hierarchy_position=position,
                region_id=region.id,
                strategy_id=strategy_id,
                is_initial_region=False,
            )
        )

    initial_position = num_merges + 1
    for region_id in result.initial_region_ids:
        region = result.all_regions[region_id]
        proposals.append(
            Proposal(
                bbox=region.bbox,
                priority=float(initial_position),
                hierarchy_position=initial_position,
                region_id=region.id,
                strategy_id=strategy_id,
                is_initial_region=True,
            )
        )
    return ProposalSet(proposals)


def combine_proposal_sets(proposal_sets: Sequence[ProposalSet]) -> ProposalSet:
    """Concatenate proposal sets from several strategies, keeping provenance.

    Reference
    ---------
    ``demoPascal2007.m``: ``boxes{i} = cat(1, boxesT{:});`` -- the sets are simply
    concatenated before the shared ranking step.

    Parameters
    ----------
    proposal_sets : sequence of ProposalSet
        Each must come from a different strategy; identical strategy ids in two
        different sets make provenance ambiguous and are rejected.

    Returns
    -------
    ProposalSet
        All proposals, in the order the sets were given.  An empty sequence
        yields an empty set rather than an error.

    Complexity
    ----------
    ``O(sum of set sizes)``.
    """
    seen_strategies: set[str] = set()
    combined: list[Proposal] = []
    for proposal_set in proposal_sets:
        strategies = set(proposal_set.strategy_ids)
        overlap = strategies & seen_strategies
        if overlap:
            raise ValueError(
                f"strategy id(s) {sorted(overlap)} appear in more than one proposal set; "
                "give every grouping run a distinct strategy_id so provenance stays unambiguous"
            )
        seen_strategies |= strategies
        combined.extend(proposal_set.proposals)
    return ProposalSet(combined)


def rank_proposals(proposal_set: ProposalSet, *, seed: int = 0) -> ProposalSet:
    """Apply the paper's pseudo-random ranking ``v = RND * i``, best first.

    Reference
    ---------
    IJCV 2013, Section 3.3 (quoted in the module docstring); the reference does
    ``priority = priority .* rand(size(priority)); sort(priority, 'ascend')``.

    Why randomise at all: the paper explains that ordering by hierarchy position
    alone "would too heavily emphasize large regions" once results from up to 80
    strategies are combined.

    Parameters
    ----------
    proposal_set : ProposalSet
        Proposals whose ``priority`` is still the integer position ``i``.
    seed : int
        Seed of the ``numpy.random.Generator``.  Randomness is always seeded, so
        a run is reproducible; the same seed gives byte-identical order.

    Returns
    -------
    ProposalSet
        A new set, sorted ascending by ``v = RND * i``, each proposal's
        ``priority`` replaced by its ``v``.  ``hierarchy_position`` is untouched,
        so the original ``i`` remains inspectable.

    Complexity
    ----------
    ``O(M log M)`` for the sort, ``O(M)`` random draws.

    IMPLEMENTATION NOTE:
        Ties (possible when two ``v`` values coincide exactly) are broken by a
        stable sort, i.e. by the order the proposals were combined in.  Neither
        the paper nor the reference specifies this; a stable sort is the choice
        that keeps runs reproducible.
    """
    if not proposal_set.proposals:
        return ProposalSet([])
    rng = np.random.default_rng(seed)
    positions = proposal_set.hierarchy_positions.astype(np.float64)
    values = rng.random(positions.shape[0]) * positions
    order = np.argsort(values, kind="stable")
    ranked = [
        Proposal(
            bbox=proposal_set.proposals[index].bbox,
            priority=float(values[index]),
            hierarchy_position=proposal_set.proposals[index].hierarchy_position,
            region_id=proposal_set.proposals[index].region_id,
            strategy_id=proposal_set.proposals[index].strategy_id,
            is_initial_region=proposal_set.proposals[index].is_initial_region,
        )
        for index in order.tolist()
    ]
    return ProposalSet(ranked)


def generate_proposals(
    hierarchies: Mapping[str, GroupingResult],
    *,
    seed: int = 0,
    min_box_size: int = 0,
    remove_duplicates: bool = True,
) -> ProposalSet:
    """Run the whole Phase 6 pipeline over one or more hierarchies.

    Reference
    ---------
    The exact order of ``demoPascal2007.m``: collect -> concatenate -> randomised
    ascending ranking -> minimum-size filter -> exact-duplicate removal.

    Parameters
    ----------
    hierarchies : Mapping[str, GroupingResult]
        Strategy id -> completed hierarchy.  Using a mapping makes duplicate
        strategy ids impossible.  An empty mapping returns an empty set.
    seed : int
        Seed for the pseudo-random ranking.
    min_box_size : int
        Minimum box width *and* height in pixels; ``0`` disables the filter.  The
        reference's VOC protocol uses 20 (``minBoxWidth``), which is
        reference-defined rather than stated in the paper.
    remove_duplicates : bool
        Whether to drop exact duplicate boxes, keeping the highest-ranked copy.

    Returns
    -------
    ProposalSet
        Ranked, filtered and deduplicated; ``proposal_set.boxes`` is the
        ``(M, 4)`` array of candidate windows.

    Complexity
    ----------
    ``O(R_total)`` to collect (``R_total = sum of 2*N0-1``), ``O(R_total log
    R_total)`` to rank, ``O(M)`` to filter and ``O(M)`` expected to deduplicate
    by hashing the four coordinates -- no ``O(M^2)`` pairwise comparison anywhere.
    """
    if min_box_size < 0:
        raise ValueError(f"min_box_size must be >= 0, got {min_box_size}")

    per_strategy = [
        proposals_from_hierarchy(result, strategy_id)
        for strategy_id, result in hierarchies.items()
    ]
    combined = combine_proposal_sets(per_strategy)
    if not combined.proposals:
        return combined

    ranked = rank_proposals(combined, seed=seed)

    boxes = ranked.boxes
    kept = filter_boxes_by_min_size(boxes, min_box_size)
    if kept.shape[0] != len(ranked):
        ranked = ranked.select(kept.tolist())
        boxes = ranked.boxes

    if remove_duplicates and len(ranked):
        ranked = ranked.select(unique_box_indices(boxes).tolist())
    return ranked


def proposal_boxes(proposal_set: ProposalSet) -> np.ndarray:
    """Return the ``(M, 4)`` int32 box array of a proposal set (thin alias)."""
    if not proposal_set.proposals:
        return np.zeros((0, 4), dtype=BOX_DTYPE)
    return proposal_set.boxes
