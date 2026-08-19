# Selective Search From Scratch

From-scratch reproduction of the traditional object-recognition pipeline — graph
segmentation, region grouping, SIFT, bag-of-words, spatial pyramid, kernel SVM,
hard-negative mining and VOC evaluation — implemented in NumPy/SciPy with no
black-box vision library, and traced line by line to the papers that define it:

1. **P. F. Felzenszwalb & D. P. Huttenlocher.**
   *Efficient Graph-Based Image Segmentation.* IJCV 59(2):167–181, 2004.

2. **K. E. A. van de Sande, J. R. R. Uijlings, T. Gevers, A. W. M. Smeulders.**
   *Segmentation as Selective Search for Object Recognition.* ICCV 2011.

3. **J. R. R. Uijlings, K. E. A. van de Sande, T. Gevers, A. W. M. Smeulders.**
   *Selective Search for Object Recognition.* IJCV 104(2):154–171, 2013.

Pipeline:

Image
-> Graph-based initial segmentation
-> Region representation
-> Selective Search hierarchical grouping
-> Region proposals
-> Dense SIFT / Color SIFT
-> Visual vocabulary
-> Bag of Visual Words
-> Spatial Pyramid
-> SVM
-> Hard-negative mining
-> Duplicate removal
-> VOC evaluation

This is a reproduction **pipeline**, not a claim to have reproduced the published
numbers. Several components are documented approximations or substitutions, and
**no full PASCAL VOC run has been executed here** — see
[Known limitations](#known-limitations).

## Implementation status

| Phase | Modules | Status |
| --- | --- | --- |
| 1. Graph-based initial segmentation | `segmentation/` | implemented + tested |
| 2. Region representation + adjacency graph | `selective_search/region.py`, `selective_search/adjacency.py` | implemented + tested |
| 3. Regional colour + texture descriptors | `selective_search/color_hist.py`, `texture_hist.py`, `color_space.py`, `histogram.py` | implemented + tested |
| 4. Region-pair similarities | `selective_search/similarity.py` | implemented + tested |
| 5. Hierarchical grouping | `selective_search/hierarchical_grouping.py` | implemented + tested |
| 6. Object proposals | `selective_search/proposals.py`, `detection/bbox.py`, `detection/duplicate_removal.py` | implemented + tested |
| 7. Local recognition descriptors | `recognition/dense_sift.py`, `recognition/color_sift.py` | implemented + tested |
| 8. Visual vocabulary + bag-of-words | `recognition/vocabulary.py`, `recognition/bow.py`, `training/build_vocabulary.py` | implemented + tested |
| 9. Spatial pyramid | `recognition/spatial_pyramid.py` | implemented + tested |
| 10. HIK SVM + initial training | `recognition/hik_svm.py`, `training/sample_training_regions.py`, `training/train_svm.py`, `evaluation/iou.py` | implemented + tested |
| 11. Hard-negative mining + detector | `training/hard_negative_mining.py`, `training/retrain_svm.py`, `detection/detector.py`, `recognition/fast_hik.py` | implemented + tested |
| 12. VOC dataset layer, AP/mAP, experiments, reproducibility | `datasets/`, `evaluation/voc_ap.py`, `evaluation/detection_eval.py`, `evaluation/proposal_recall.py`, `experiments/`, `scripts/` | implemented + tested |

589 tests, none of which require network access or the real dataset.

## Repository structure

```
segmentation/        Phase 1    gaussian, graph, union_find, felzenszwalb
selective_search/    Phases 2-6 region, adjacency, color_hist, texture_hist, similarity,
                                hierarchical_grouping, proposals, pipeline
recognition/         Phases 7-10 dense_sift, color_sift, vocabulary, bow,
                                spatial_pyramid, hik_svm, fast_hik
training/            Phases 8,10,11 build_vocabulary, sample_training_regions, train_svm,
                                hard_negative_mining, retrain_svm
detection/           Phases 6,11 bbox, duplicate_removal, detector
datasets/            Phase 12   voc, annotations, splits, transforms
evaluation/          Phases 10,12 iou, proposal_recall, voc_ap, detection_eval, timing
experiments/         Phase 12   recall/ablation/detection experiments + runtime
scripts/             Phase 12   download, prepare, generate, extract, train, detect, evaluate
configs/                        segmentation(+_fh_paper), selective_search, recognition,
                                iccv2011, ijcv2013, ijcv2013_quality, voc07_smoke
tests/                          589 tests, offline
```

## Setup

Pick **one** environment; the reference one is the container.

**Conda**

    conda env create -f environment.yml     # or: conda env update -f environment.yml --prune
    conda activate selective-search
    pip install -e .

**venv / pip**

    python3.11 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt && pip install -e .

**Docker**

    make docker-build
    make docker-test      # the test suite, in a clean container
    make docker-shell

Pinned: Python 3.11, NumPy 1.26.4, SciPy 1.13.1, scikit-learn 1.5.2, Pillow
10.4.0, matplotlib 3.9.2, PyYAML 6.0.2. Every `make` target accepts `PYTHON=` if
you are not inside the environment:

    make smoke PYTHON=$(conda run -n selective-search which python)

## Quick start

**1. Single image, no dataset needed** — prints the shape trace of every stage
(graph nodes/edges, regions, RAG edges, hierarchy, proposals, descriptors,
bag-of-words, spatial feature) and saves the visualisations:

    python main.py --image path/to/image.jpg --descriptors \
        --save-visualization outputs/figures/demo.png

**2. Smoke test — the whole pipeline in seconds, offline:**

    make smoke                       # or: bash scripts/run_smoke.sh

It builds a tiny synthetic VOC-format dataset, then runs proposals → vocabulary →
features → SVM → hard-negative mining → detection → VOC AP → proposal recall.
**NOT A PAPER REPRODUCTION**: the numbers are meaningless; it exists to prove that
every stage connects and the artifacts have the right shapes.

**3. Checks:**

    make test        # pytest -v tests
    make lint        # ruff check . && mypy ...

## Getting PASCAL VOC 2007

    make data                     # scripts/download_voc.sh + scripts/prepare_voc.py

Downloads `VOCtrainval_06-Nov-2007.tar` and `VOCtest_06-Nov-2007.tar` from the
official host (`host.robots.ox.ac.uk`) into `data/raw/`, extracts them, and
verifies the layout. It is idempotent: existing, valid data is never re-downloaded
or overwritten. `scripts/prepare_voc.py` only verifies and summarises — the raw
dataset is treated as immutable and is never copied or rewritten.

## Full reproduction run

    make all CONFIG=configs/iccv2011.yaml

or stage by stage:

    make proposals  CONFIG=configs/iccv2011.yaml
    make vocabulary CONFIG=configs/iccv2011.yaml
    make features   CONFIG=configs/iccv2011.yaml
    make train      CONFIG=configs/iccv2011.yaml
    make detect     CONFIG=configs/iccv2011.yaml
    make evaluate   CONFIG=configs/iccv2011.yaml
    make experiments CONFIG=configs/iccv2011.yaml

**Which configuration.** The default is `configs/iccv2011.yaml`: the setting this
repository reproduces most completely, because every component ICCV 2011 names is
implemented. `configs/ijcv2013.yaml` (Fast, 8 strategies) and
`configs/ijcv2013_quality.yaml` (Quality, 80) are provided too, but IJCV 2013
names two components that are not available here (Extended OpponentSIFT, colour
space `C`). The two papers' settings are never merged into one hybrid config.

**Cost.** A paper configuration is expensive: 9,963 images, up to 80 grouping
strategies each, dense SIFT at *every pixel*, and a 360,000-d feature per proposal
— 1.44 MB per proposal at float32, which `scripts/extract_features.py` prints as a
storage estimate before it starts. Expect days of CPU time and hundreds of
gigabytes. Run `make smoke` first.

**Restartability.** Every expensive artifact carries the fingerprint of the
configuration that produced it. Re-running reuses valid entries; a changed
configuration raises an error naming both fingerprints instead of silently mixing
experiments (`--force` regenerates deliberately). `make clean` removes only tool
caches — never `data/cache/` or `checkpoints/`.

## Experiments

| command | what it measures |
| --- | --- |
| `python -m experiments.proposal_recall` | recall vs IoU threshold, ABO, MABO |
| `python -m experiments.proposal_count_vs_recall` | recall vs number of proposals kept |
| `python -m experiments.segmentation_quality` | effect of the segmentation scale `k` |
| `python -m experiments.color_descriptor_ablation --axis {color_space,similarity,k}` | the three diversification axes (IJCV Tables 3–4) |
| `python -m experiments.hard_negative_ablation --rounds 0,1,2` | AP vs mining rounds |
| `python -m experiments.full_voc_detection` | the complete detection run |
| `python -m experiments.compare_to_paper` | reproduced vs published numbers |
| `python -m experiments.hog_vs_bow` | **unavailable** — HOG is not implemented; the script says so and exits rather than faking it |

`compare_to_paper.py` reads a reference file in which every published number must
carry a `source:` citation; no paper values are hard-coded in this repository.

## Expected outputs

    data/cache/proposals/<dataset>/<split>/<id>.npz    boxes, priorities, region_ids,
                                                       strategy_ids, fingerprint
    data/cache/features/<dataset>/<split>/<id>.npz     features (M, C*V) float32, boxes,
                                                       is_ground_truth, fingerprint
    checkpoints/vocabularies/<descriptor>.npz          centres (V, D) + JSON metadata
    checkpoints/svm/<class>/{initial,round_XX,final}.npz
    outputs/detections/<dataset>/<split>/<class>.npz   boxes, scores, image_ids
    outputs/detections/<dataset>/<split>/<class>.txt   VOC submission format
    outputs/metrics/<dataset>_<split>_detection.json   per-class AP, mAP, metadata
    outputs/experiments/<experiment>/<UTC timestamp>/
        config.json  metrics.json  environment.json  timing.json  figures/

`environment.json` records the config fingerprint, the seed, the git commit and
dirty flag, the platform and every library version — enough to explain a number
after the fact. Checkpoints and caches are `.npz` + JSON, loaded with
`allow_pickle=False`; nothing in this repository is pickled.

## Evaluation protocol

Implemented from the specification, not from memory:

* **IoU ≥ 0.5** — VOC 2007 devkit §4.4. The devkit *text* says the overlap "must
  exceed 50%" while the devkit *code* tests `>=`; published numbers come from the
  code, so `>=` is implemented and the discrepancy is documented in
  `evaluation/voc_ap.py` rather than quietly resolved.
* **One detection per object** — "5 detections of a single object is counted as 1
  correct detection and 4 false detections"; matching is greedy in score order and
  a ground-truth box can be claimed only once.
* **Difficult objects are ignored** — a detection matching one is neither a true
  nor a false positive and is dropped entirely; they are excluded from the recall
  denominator too.
* **VOC2007 AP = 11-point interpolated AP** — Everingham et al., IJCV 2010 §4.2:
  `AP = (1/11) Σ_{r ∈ {0, 0.1, …, 1}} max_{r̃ ≥ r} p(r̃)`. The later all-points
  ("area") definition is a separately named mode and the two are never mixed.
* **mAP** = unweighted mean of the per-class APs.
* **Proposal recall** — best overlap `max_p IoU(p, g)` per ground-truth object;
  recall at `t` counts objects whose best overlap is ≥ `t`. ABO is the mean best
  overlap; MABO averages ABO over classes (IJCV 2013 §5).

## Known limitations

Collected here rather than left scattered; each is marked `IMPLEMENTATION NOTE:`
at its site in the source.

1. **IJCV texture histogram bin edges — unresolved.** IJCV 2013 §3.2 fixes ten
   bins per (channel, orientation) but not their edges, and the code that would
   settle it (`BlobStructTextureHist.p`) ships as an obfuscated MATLAB P-file.
   Each response plane is binned over its whole-image min–max. Re-checked in
   Phase 4; no new evidence surfaced.
2. **Colour space `C` is not implemented.** IJCV 2013 lists eight colour spaces
   but defines `C` only by citation to a source not available here. Seven are
   implemented. `C` appears in neither the Fast nor the Quality grid, so the
   published configurations are unaffected.
3. **The ICCV spatial layout is inferred.** ICCV 2011 states 4,096 words and "4
   levels" but never lists the divisions; IJCV 2013's 1×1+2×2+3×3+4×4 is assumed,
   making the ICCV feature 3 × 4,096 × 30 = 368,640. That number follows from the
   assumption, not from the paper, and is labelled as such wherever it appears.
4. **Extended OpponentSIFT is not implemented.** IJCV 2013 uses it, defining it by
   reference to a UvA technical report that is not available;
   `configs/ijcv2013.yaml` substitutes plain OpponentSIFT (TPAMI 2010) and marks
   the substitution. ICCV 2011, which uses OpponentSIFT directly, is unaffected.
5. **Fast HIK is implemented but is not the default.** Maji, Berg & Malik's exact
   `O(D log S)` additive form matches the kernel expansion to ~1e-15; their two
   `O(D)` approximations are bounded-error, and tests bound that error rather than
   asserting equality. The `O(D·S)` expansion stays the default and the
   correctness reference — the papers use the approximation at test time.
6. **The SVM `C` is a project default.** Neither paper states it (TPAMI 2010 gives
   a cross-validation *procedure*); `C = 1.0` is used and marked.
7. **Some Selective Search details come from code, not papers** — `min_size`, the
   4-connected region adjacency, tie-breaking in the grouping heap, the exact
   duplicate-removal rule. Each cites the reference source file. Phase 1 was
   verified pixel-identical against a compiled build of the authors' `segment`.
8. **ICCV 2011 is reproduced more completely than IJCV 2013**, for reasons 2 and 4
   above. `configs/iccv2011.yaml` is therefore the default configuration.
9. **No full PASCAL VOC run has been executed in this repository.** The pipeline is
   implemented and smoke-tested end to end on synthetic data. No AP, mAP or recall
   numbers for VOC are reported here, and none are invented; running `make all` is
   what produces them.

## References

* P. F. Felzenszwalb, D. P. Huttenlocher. *Efficient Graph-Based Image
  Segmentation.* IJCV 59(2):167–181, 2004.
* K. E. A. van de Sande, J. R. R. Uijlings, T. Gevers, A. W. M. Smeulders.
  *Segmentation as Selective Search for Object Recognition.* ICCV 2011.
* J. R. R. Uijlings, K. E. A. van de Sande, T. Gevers, A. W. M. Smeulders.
  *Selective Search for Object Recognition.* IJCV 104(2):154–171, 2013.
* D. G. Lowe. *Distinctive Image Features from Scale-Invariant Keypoints.*
  IJCV 60(2):91–110, 2004.
* K. E. A. van de Sande, T. Gevers, C. G. M. Snoek. *Evaluating Color Descriptors
  for Object and Scene Recognition.* IEEE TPAMI 32(9):1582–1596, 2010.
* S. Lazebnik, C. Schmid, J. Ponce. *Beyond Bags of Features: Spatial Pyramid
  Matching for Recognizing Natural Scene Categories.* CVPR 2006.
* S. Maji, A. C. Berg, J. Malik. *Classification Using Intersection Kernel Support
  Vector Machines is Efficient.* CVPR 2008.
* M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, A. Zisserman. *The
  PASCAL Visual Object Classes (VOC) Challenge.* IJCV 88(2):303–338, 2010.
* M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn, A. Zisserman. *The
  PASCAL Visual Object Classes Challenge 2007 (VOC2007) Development Kit.* 2007.
* J. M. Geusebroek, R. van den Boomgaard, A. W. M. Smeulders, H. Geerts. *Color
  Invariance.* IEEE TPAMI 23(12):1338–1350, 2001.
* W. T. Freeman, E. H. Adelson. *The Design and Use of Steerable Filters.* IEEE
  TPAMI 13(9):891–906, 1991.

Third-party code consulted for verification but **not vendored**: Felzenszwalb's
`segment.zip` (GPL) and Uijlings' `SelectiveSearchCodeIJCV`.

## Per-phase notes

What each paper states, what the released code does, and every deviation. The
module docstrings quote the sources directly; this is the guided tour.

### Phase 1 — Felzenszwalb & Huttenlocher (IJCV 2004)

    image (H, W, 3) uint8
      -> segmentation.gaussian.gaussian_blur      -> (H, W, 3) float32
      -> segmentation.graph.build_pixel_graph     -> edge list src/dst/weight, each (E,)
      -> segmentation.felzenszwalb.segment_graph  -> DisjointSetForest over H*W elements
      -> minimum-size post-processing (optional)
      -> label map (H, W) int32 with values 0 .. R-1

Paper details that are reproduced here: 8-connected grid graph and
`w = |I(p_i) - I(p_j)|` (Section 5), Gaussian pre-smoothing with `sigma = 0.8`
(Section 5), `Int` / `Dif` / `MInt` / `tau(C) = k/|C|` (eqs. 1-5), Algorithm 1
with union-by-rank + path-compression union-find (Section 4.1), and both colour
strategies of Section 5 (per-channel intersection, or a single colour-distance
graph). Deviations are marked `IMPLEMENTATION NOTE:` in the source, and
`segmentation/felzenszwalb.py` carries a "Parameter provenance" table saying, for
every knob, whether it comes from the paper, from the authors' released code, or
from a decision made in this project.

#### Two configurations, deliberately different

| | A: paper-faithful | B: Selective Search pipeline |
| --- | --- | --- |
| file | `configs/segmentation_fh_paper.yaml` | `configs/segmentation.yaml` |
| `min_size` | `0` — Algorithm 1 only | `50` — **post-processing, not in the paper** |
| `color_handling` | `per_channel_intersection` (paper's own choice) | `single_graph` |
| used by | paper reproduction / sanity checks | `configs/selective_search.yaml`, `main.py` |

`min_size` is never presented as part of Algorithm 1: it lives in its own
function (`enforce_minimum_component_size`), it defaults to `0` in
`segment_image`, the demo prints which variant ran, and `tests/test_configs.py`
fails if configuration A ever acquires a non-zero `min_size`.

#### Colour handling: what the sources actually say

* **Felzenszwalb & Huttenlocher (paper, Section 5)** prefer running the algorithm
  once per RGB plane and intersecting the three sets of components
  ("experimentally we obtained better results by intersecting"), and name the
  single-colour-distance-graph as an alternative.
* **The authors' released implementation** (`segment.zip` v1.0, GPL,
  <http://cs.brown.edu/people/pfelzens/segment/>) implements the *alternative*:
  `segment-image.h` builds one graph with `sqrt(dR^2 + dG^2 + dB^2)` weights.
* **Both Selective Search papers are silent** on channel combination. They state
  they use the "fast" / "fastest, publicly available" method of [FH] (ICCV 2011
  §3.1, IJCV 2013 §3.2). What they *do* specify is the colour **space** the
  segmentation runs in — a different question, handled later by colour-space
  conversion.

Conclusion: `single_graph` stays the pipeline default (configuration B) because
the code Selective Search used behaves that way; `per_channel_intersection` is
the default of configuration A because that is what the paper text prefers.

#### Verified against the reference implementation

With configuration B's settings, this implementation produces a **pixel-identical
partition** to the compiled reference `segment` binary on a 600x512 photo:

| k | min | reference regions | this repo |
| --- | --- | --- | --- |
| 50 | 0 | 8341 | 8341 |
| 50 | 50 | 638 | 638 |
| 300 | 0 | 1926 | 1926 |
| 300 | 50 | 255 | 255 |

(The reference C++ code is GPL and is not vendored into this repository; the
comparison was run against a local build of the authors' download.)

Run the demo (works without any dataset — falls back to a synthetic image):

    make demo
    python main.py --image path/to/image.jpg --verbose
    python main.py --config configs/segmentation_fh_paper.yaml

The algorithms themselves never read the config: `main.py` resolves it and passes
every parameter explicitly.

    make test     # pytest -v tests
    make lint     # ruff check . && mypy (all packages)

### Phase 2 — region representation and the Region Adjacency Graph

The pipeline changes data structure here, which is the point of the phase:

    RGB image             (H, W, 3)  dense array
      -> label map        (H, W)     dense array of integer labels     [Phase 1]
      -> Region records   R entries  dict[int, Region]                 [Phase 2]
       + adjacency graph  sparse     dict[int, set[int]]               [Phase 2]

A `Region` holds `id`, `size`, `bbox`, and the two Phase 3 descriptor slots
(`color_hist`, `texture_hist`, both `None` for now). It does **not** hold its
pixels: `label_map == region.id` already answers that, and every quantity
Selective Search needs is a summary of the pixel set, not the set itself.

The RAG is a sparse dict of sets, never a dense `R x R` matrix — on a real photo
at k=50/min=0 the graph has 8341 nodes and 15875 edges, where the matrix would
have 69.6 million entries. (The reference code *does* allocate the dense matrix;
it can afford to because it always runs with a minimum region size.)

**Bounding-box convention:** `[x1, y1, x2, y2)` — lower bounds inclusive, upper
bounds exclusive, zero-based, x = column. A single pixel at `x=4, y=7` is
`[4, 7, 5, 8)`. VOC (1-based inclusive `[xmin, ymin, xmax, ymax]`) and the
reference code (1-based inclusive `[rowBegin, colBegin, rowEnd, colEnd]`) differ
and are converted at the boundary, never mixed in.

**Adjacency neighbourhood: 4-connected.** Both Selective Search papers are silent
on this (IJCV 2013 Algorithm 1 says only "foreach Neighbouring region pair"; the
"4 and 8 neighbours" passage in §5.1.2 is about LBP texture descriptors, not
adjacency). The authors' released code decides it: in
`SelectiveSearchCodeIJCV/Dependencies/FelzenSegment/mexFelzenSegmentIndex.cpp`
the neighbour matrix is filled from the pixel above and the pixel to the left
only — no diagonal. Regions touching only at a corner are therefore not
neighbours; `connectivity=8` exists for ablations. Note the deliberate asymmetry
inherited from the reference: the Phase 1 *pixel* graph is 8-connected while
*region* adjacency is 4-connected.

That same download also confirms the Phase 1 colour-handling conclusion outright:
the FH copy bundled with the Selective Search release is Felzenszwalb's
`segment-image.h` verbatim (only `#include` quoting and `rand()`/`random()`
differ), so Selective Search demonstrably ran the single-graph colour variant.

### Phase 3 — regional colour and texture descriptors

    RGB image (H, W, 3)
      -> convert_color_space          -> (H, W, C) float32 on the [0, 255] scale
      -> compute_color_histograms     -> R vectors of C*25   (75 for C=3)
      -> oriented_gaussian_derivatives-> (H, W, C, 8) signed responses, sigma=1
      -> compute_texture_histograms   -> R vectors of C*8*10 (240 for C=3)

Both descriptors come from Uijlings et al., IJCV 2013, §3.2, quoted verbatim in
the module docstrings: **25 bins per channel → n = 75** for colour, and
**Gaussian derivatives in 8 orientations, 10 bins each → n = 240** for texture,
both L1-normalised.

Three distinctions the code is explicit about:

* **This texture descriptor is not HOG.** The 8 orientations are 8 oriented
  Gaussian-derivative *filters*; what gets binned into 10 bins is each filter's
  *response value*, not an angle. So "8 orientations" means 8 response images per
  channel — neither 8 bins of one histogram nor 8 independent derivatives.
* **ICCV 2011 ≠ IJCV 2013.** van de Sande et al. use `S = S_size + S_texture`
  with no colour histogram at all, and their texture "aggregate[s] the gradient
  magnitude in 8 directions", i.e. 8×3 = **24** dimensions with no sub-histogram.
  The 240-d descriptor here is the IJCV 2013 one; the two are not interchangeable.
* **This is not SIFT.** The SIFT / OpponentSIFT / RGB-SIFT of IJCV 2013 §4 are
  Phase 7 recognition descriptors over proposal windows, untouched here.

**Merging (IJCV 2013 eq. 2).** `merge_histograms` implements
`C_t = (|a| C_a + |b| C_b) / (|a| + |b|)`, which is *exact* here because every
pixel contributes equal mass (C counts for colour, C·8 for texture) and the
whole descriptor is L1-normalised — so Phase 5 never has to revisit pixels. Tests
check the merged vector equals the histogram recomputed from the union's pixels.

**Efficiency.** One `bincount` over all pixel×channel(×orientation) contributions,
never a per-region image scan: `O(H·W·C)` for colour and `O(H·W·C·(r+8))` for
texture — 0.23 s for both on a 600×512 photo with 255 regions.

**Steerability.** The 8 oriented responses are computed from just two filterings
as `cos φ·I_x + sin φ·I_y`. For first-order Gaussian derivatives that is exact
(Freeman & Adelson, TPAMI 1991), and a test verifies it against explicitly
rotated 2-D kernels — which also stands in for a reference comparison, since the
authors' `BlobStructTextureHist.p` / `BlobStructColourHist.p` ship as obfuscated
MATLAB P-files and `Image2ColourSpace` is absent from the release.

**Colour spaces.** Seven of the paper's eight (`rgb`, `intensity`, `lab`, `rgi`,
`hsv`, `normalized_rgb`, `hue`); `C` is omitted because IJCV 2013 defines it only
by citation. All map to a fixed `[0, 255]` scale so histogram bin edges never
depend on the image.

### Phase 4 — region-pair similarities

Two formulations, deliberately kept apart:

| | ICCV 2011 §3.1 | IJCV 2013 §3.2 |
| --- | --- | --- |
| combination | `S = S_size + S_texture` (fixed) | `s = a1·colour + a2·texture + a3·size + a4·fill`, `a_i ∈ {0,1}` (eq. 6) |
| colour term | none | eq. (1), histogram intersection over the 75-d histogram |
| texture descriptor | 8 gradient magnitudes/channel (24-d) | 8 orientations × 10 bins/channel (240-d) |

The formulas:

    s_colour  = Σ_k min(c_i[k], c_j[k])                                   eq. (1)
    s_texture = Σ_k min(t_i[k], t_j[k])                                   eq. (3)
    s_size    = 1 − (|r_i| + |r_j|) / |im|                                eq. (4)
    s_fill    = 1 − (|BB_ij| − |r_i| − |r_j|) / |im|                      eq. (5)

Each term is in `[0, 1]`; the combined similarity is an **unweighted** sum, so a
four-term strategy ranges over `[0, 4]` — `SimilarityStrategy.maximum` states
this, because only the ordering matters to the grouping loop.

Three points that needed checking rather than remembering:

* **eq. (5) has a typo.** As printed it subtracts `size(r_i)` twice and never
  `size(r_j)`. The prose ("not covered by the regions of ri and rj") and symmetry
  identify the intended form, which is what is implemented.
* **The ICCV 2011 size term reads backwards.** ICCV gives no equation and calls
  it "the fraction of the image that the segment a and b jointly occupy" — the
  complement of eq. (4) — yet the next sentence says it "encourages small regions
  to merge early", which only holds for the complement of *that*. The authors'
  released `SSSimSize.m` settles it: `(imSize - size(a) - size(b)) ./ imSize`,
  i.e. eq. (4). Both formulations use it; the ICCV phrasing is loose wording.
* **ICCV descriptors are not IJCV descriptors.** A strategy carries its paper,
  and `validate_similarity_inputs` rejects a 240-d descriptor under an ICCV
  strategy (and a 24-d one under an IJCV strategy) with an explicit message,
  instead of silently reinterpreting it. The ICCV maths is complete and tested
  against a hand-built 24-d descriptor; it becomes usable once an ICCV descriptor
  generator exists.

**Cost per pair:** `O(D_color + D_texture)` plus `O(1)` geometry, and no pixel or
label-map access at all — which is what makes Phase 5's repeated re-scoring after
every merge affordable. `similarity()` validates; `similarity_unchecked()` is the
loop version, paired with one `validate_similarity_inputs()` sweep per image.

### Phase 5 — greedy hierarchical grouping

IJCV 2013 Algorithm 1, verbatim: score every neighbouring pair, repeatedly merge
the most similar pair, drop the similarities that referenced either child, score
only the new region against its neighbours, and keep every region ever made
("Extract object location boxes L from all regions in R").

    N0 initial regions  ->  N0 − 1 merges  ->  2·N0 − 1 regions, one root

Active regions and generated regions are tracked separately (`active = N0 − k`,
`generated = N0 + k` after k merges). The reference implementation allocates
exactly `numBlobs * 2 - 1` slots, and its `hierarchy` array is a child→parent map
(`RecreateBlobHierarchy.m`) — `GroupingResult.parent` mirrors it.

**Heap.** Entries are `(−similarity, left_id, right_id)` with `left_id < right_id`
in a `heapq` min-heap. A pair is **stale** exactly when either id is no longer
active; since ids increase monotonically and are never reused, that single
membership test is sufficient — no version counters, no heap surgery. Stale
entries are popped and skipped.

**Ties.** Unspecified by both papers, and the reference's grouping routine ships
as a P-file, so this is a documented project decision: the heap tuple resolves
ties lexicographically by the canonical pair, so the lowest region ids merge
first. Every comparison is total, nothing depends on `set` iteration order, and
repeated runs are byte-identical (tested).

**No pixels.** `group_regions()` takes `regions, adjacency, image_area, strategy`
and an optional `on_merge` observer — there is no image, no label map, and no
callback that could reach them. Merged descriptors come from IJCV eq. (2), never
from a rescan. A test asserts the signature itself.

**Disconnected input is rejected** rather than silently returning a forest: both
papers group "until the whole image becomes a single region", which Algorithm 1's
`while S ≠ ∅` reaches only on a connected graph. Phase 2 adjacency always is.

**Cost** — init `O(E·D)` similarities plus `O(E log E)` pushes; each merge `O(D)`
to combine descriptors, `O(deg(a)+deg(b))` to rewire, `O(deg(t)·D)` for new
similarities. Overall `O(P·D + P log P)` where `P = E + Σ_t deg(t)` is the number
of pair similarities ever computed — not bounded by `E`, and `O(R²)` in the worst
case, since merging grows degrees. On a 600×512 photo: 255 initial regions, 634
RAG edges, 254 merges, 509 regions, 20 ms.

### Phase 6 — object proposals (end of the core generator)

    GroupingResult (Phase 5)
      -> Proposal objects       all 2·N0−1 hierarchy regions, bbox + provenance
      -> combined               concatenation across strategies
      -> ranked                 v = RND · i, ascending          (IJCV §3.3)
      -> min-size filter        width and height ≥ 20 px        (reference only)
      -> exact-duplicate removal                                (BoxRemoveDuplicates.m)
      -> boxes (M, 4) int32

**Candidates:** every hierarchy region. Algorithm 1 ends with "Extract object
location boxes L from *all regions in R*"; ICCV 2011 §3.1 says "all segments
throughout the hierarchy (*including initial segments*)". The reference does both
explicitly — merged boxes `boxes{i}(numBlobs+1:end,:)` plus "% Also save the
initial boxes". Both the **whole-image root** and the **initial regions** are
kept, with dedicated tests.

**Ranking is a priority, not a score — lower is better.** `v = RND × i` with
`i = 1` at the top of the hierarchy (the root), initial regions all sharing the
worst `i`. The reference builds the same thing: `priority = (nMerged:-1:1)'`, the
initial regions at `nMerged+1`, then `priority .* rand(...)` and `sort(...,
'ascend')`. `ProposalSet` therefore exposes `.priorities`, not `.scores` —
calling it a score would invite exactly the wrong comparison, and no classifier
exists until Phase 9. The randomness is always seeded here (the paper's `RND` is
not), so runs are reproducible.

**Duplicates ≠ NMS.** `BoxRemoveDuplicates.m` is `unique(boxes, 'rows', 'first')`:
*exact* coordinate equality, keeping the first — which, because ranking happens
first, is the best-ranked copy. Overlapping-but-distinct windows are all kept; a
98%-IoU pair survives intact (tested). Score-based suppression belongs to the
detector.

**Box convention.** `detection/bbox.py` is the array-level layer, same
`[x1, y1, x2, y2)` convention as Phase 2, with explicit `to_voc`/`from_voc` for
VOC's 1-based inclusive boxes — internal `[0,0,1,1)` ↔ VOC `[1,1,1,1]`, both one
pixel, round-trip tested.

**Diversification.** IJCV Table 4's Fast (2 colour spaces × 2 k × 2 similarity
subsets = 8) and Quality (5 × 4 × 4 = 80) live in
`configs/selective_search.yaml`; `diversification_grid()` and
`parse_similarity_terms("C+T+S+F")` are the typed interface, and a config test
asserts the 1/8/80 counts. **Running** the grid is not implemented — this module
consumes hierarchies that already exist.

**Cost** — `O(R_total)` to collect, `O(R_total log R_total)` to rank, `O(M)` to
filter, `O(M)` expected to deduplicate by hashing four coordinates. No `O(M²)`
comparison anywhere.

### Phase 7 — dense SIFT, OpponentSIFT, RGB-SIFT

    proposal crop (h, w, 3)
      -> intensity / opponent / RGB channels
      -> gradients, magnitude + orientation in [0, 2pi)
      -> dense grid of 16x16 windows, stride 1
      -> 4x4 cells x 8 orientation bins, trilinear weights, Gaussian window
      -> L2 -> clip at 0.2 -> L2
      -> descriptors (K, 128) or (K, 384) + positions (K, 2)

**Not the Phase 3 texture descriptor.** Phase 3 builds a 240-d *regional*
histogram to decide which regions to merge; this builds 128-d *local*
descriptors to recognise objects inside a proposal. Different papers, different
purpose.

**Sources.** Lowe (IJCV 2004 §6.1) for the descriptor — "4x4 descriptors
computed from a 16x16 sample array", "4x4x8 = 128 element feature vector",
Gaussian weighting with "sigma equal to one half the width of the descriptor
window", trilinear interpolation with weight `1 − d`, and normalise → clip at
0.2 → renormalise. ICCV 2011 §4 for the sampling — "descriptors at each pixel on
a single scale" — and for the descriptor set. van de Sande, Gevers & Snoek
(TPAMI 2010) eq. (11) for the opponent space `O1=(R−G)/√2`, `O2=(R+G−2B)/√6`,
`O3=(R+G+B)/√3`, and §III-C for OpponentSIFT ("describes all the channels in the
opponent color space using SIFT descriptors") and RGB-SIFT ("SIFT descriptors are
computed for every RGB channel independently") — hence 3×128 = **384** each.

Three things the papers do *not* pin down, marked in the source:

* **σ = 1.2 → pixels.** IJCV 2013 gives the scale but never the mapping to a
  support width; that lived in the colour-descriptor software. The support is
  therefore given directly in pixels (Lowe's 16) and σ is carried as metadata.
* **Extended OpponentSIFT** (IJCV 2013) is defined in a UvA technical report that
  isn't available — it is *not* implemented, and OpponentSIFT is not a stand-in.
* **Intensity conversion** is unspecified; BT.601 luma is used, matching Phase 3.

**Dense ≠ keypoint SIFT:** no detector and no dominant-orientation assignment, so
descriptors are upright and not rotation invariant — that is what "at each pixel"
implies. Only fully-inside windows are sampled (no padding), so a crop smaller
than 16 px yields `(0, 128)` / `(0, 2)` rather than an error. Positions are the
window *centres*, as `(x, y)`, **crop-relative** for the Phase 9 spatial pyramid,
with `to_absolute_positions()` to lift them back.

One real bug surfaced by a test: the opponent matmul leaves ~1e-14 of rounding
noise where the algebra gives exactly zero (the grey axis), and Lowe's
unconditional normalisation amplified that noise into a full-magnitude unit
vector. Fixed on both sides — eq. (11) is now evaluated as three explicit
expressions, and raw descriptors below a documented `min_norm` are emitted as
zeros.

### Phase 8 — visual vocabulary and bag-of-words

    descriptors (K, D)          K varies per proposal          [Phase 7]
      -> vocabulary (V, D)      k-means codebook, trained offline
      -> word ids (K,)          hard, Euclidean-nearest centre
      -> BoW (V,)               L1-normalised

This is where `K` disappears: a proposal of any size becomes one fixed-length
vector.

**Sources.** The SS papers give the size — ICCV 2011 §4 "a visual codebook of
size 4,096", IJCV 2013 §4 "4,000" — and defer the rest to the software of
van de Sande et al. That software's protocol is documented in TPAMI 2010 §IV,
which settles four questions in one paragraph: *"A descriptor is assigned to the
codebook element which is closest in Euclidian space. To be independent of the
total number of descriptors in an image, the feature vector is normalized to sum
to 1. The visual codebook is constructed by applying k-means clustering to
200,000 randomly sampled descriptors from the set of images available for
training."* So: **k-means**, **200,000 sampled descriptors**, **hard Euclidean
assignment**, **L1 normalisation** — none of it guessed. Cross-check: IJCV's
stated 360,000-d feature = 3 descriptor types × 4,000 words × 30 pyramid cells.

**One codebook per descriptor type.** SIFT is 128-d and the colour SIFTs 384-d, so
sharing is impossible; every vocabulary records its `descriptor_type` and rejects
descriptors of the wrong width with an explicit error.

**Delegated to scikit-learn:** the k-means optimisation only (`KMeans` /
`MiniBatchKMeans`), always with explicit `random_state` and `n_init` so nothing
depends on a version default. The sampling protocol, assignment rule, histogram
and normalisation are implemented here.

**Sampling** is single-pass reservoir sampling, so a VOC-scale descriptor stream
never has to fit in memory; a fixed seed makes the draw exactly reproducible.

**Assignment** uses `‖d−c‖² = ‖d‖² + ‖c‖² − 2d·c` with `‖d‖²` dropped (constant
per row), chunked to keep temporaries at `O(chunk × V)` rather than `O(K × V)` —
no `(K, V, D)` tensor. Ties go to the **lowest centre index** (documented; the
sources are silent).

**Checkpoints** are plain `.npz` — centres plus a small JSON metadata blob, no
pickled estimator — and load with `allow_pickle=False`.

**Cost:** training is dominated by k-means; assignment is `O(K·V·D)` and is the
expensive part of encoding — the `O(K+V)` histogram does *not* remove it.

    python -m training.build_vocabulary --image-dir data/raw/images \
        --descriptor sift --size 4096 --output checkpoints/vocabularies/sift.npz

### Phase 9 — spatial pyramid

Global bag-of-words says *what* was seen but not *where*: shuffle the descriptors
across a proposal and the vector is unchanged. The pyramid subdivides the crop,
histograms each cell, and concatenates.

    word ids (K,) + positions (K, 2) + crop (W, H)
      -> cell index per descriptor per level  (K, L)
      -> per-cell histograms                  (C, V)   each L1-normalised
      -> flatten                              (C·V,)

**The layout is not Lazebnik's.** IJCV 2013 §4 states it outright — *"a spatial
pyramid with 4 levels using a 1x1, 2x2, 3x3. and 4x4 division. This gives a total
feature vector length of 360,000"* — so **C = 1+4+9+16 = 30**, against Lazebnik's
1×1+2×2+4×4 = 21. Both papers cite Lazebnik (CVPR 2006) but call their own
division *"finer"*. `LAZEBNIK_PYRAMID` exists only for contrast.

**360,000 checks out against the paper's own number:** 3 descriptor families ×
4,000 words × 30 cells. ICCV 2011 states 4,096 words and *"4 levels"* but **not**
the divisions; assuming IJCV's layout gives 3 × 4,096 × 30 = 368,640, and that
figure is labelled an inference wherever it appears.

**Normalisation, and where the weights go.** TPAMI 2010 §IV normalises each
extracted feature vector to sum to 1 — applied here **per cell**. Its eq. (20)
then combines the cells as separate features *inside the kernel*, with weights
*"1/4 for each quarter"* and *"weight of 1"* for the whole image. So the level
weights are **not** baked into the vector; they are exposed as
`SpatialPyramid.cell_weights` for Phase 10. Baking them in would silently change
what the kernel computes.

**Boundaries** are half-open, like every box in this repo: a descriptor exactly on
a vertical split goes to the cell on its *right*, on a horizontal split to the
cell *below*. Each descriptor lands in exactly one cell per level — none lost,
none double-counted (the levels overlap by design; the cells within a level do
not).

**Order** (a documented project convention, no source fixes it): levels
coarse-to-fine, row-major within a level; families in the order ICCV lists them —
SIFT, OpponentSIFT, RGB-SIFT. Each family keeps its own vocabulary and word ids.

**Cost** `O(K·L + C·V)` — one vectorised cell lookup per level plus a single
`bincount`. No `(K, C, V)` array is ever built.

### Phase 10 — histogram-intersection kernel and the initial SVMs

    spatial feature (C·V,)
      -> K(x,y) = Σ_i w_i · min(x_i, y_i)     weighted histogram intersection
      -> one-vs-rest SVM per class
      -> decision_function(X) -> (N,)          class margin

**Kernel** — ICCV 2011 §4: *"a Support Vector Machine with a histogram
intersection kernel"* (IJCV 2013 names Shogun). **Spatial weights**: TPAMI 2010
eq. (20) combines the pyramid cells as separately weighted features — *"1/4 for
each quarter"*, *"weight of 1"* for the whole region. Phase 9 stores the feature
unweighted precisely so this stage applies them; the per-cell weights are
expanded to a per-dimension vector, which is exactly `Σ_cells w_c·HIK(x_c, y_c)`
in one pass (tested both ways). Concatenating the three descriptor families and
taking one HIK equals summing the per-family HIKs, since `min` is element-wise.

**Delegated to scikit-learn:** only the dual QP, via `SVC(kernel="precomputed")`.
The kernel is computed here and never swapped for a linear/RBF/χ² substitute. The
fitted estimator is not kept — support vectors, dual coefficients and the
intercept are extracted, so the checkpoint is a plain `.npz` (arrays + JSON, no
pickle) and `decision_function` evaluates `Σ_s α_s K(x, sv_s) + b` itself.

**Training samples** (ICCV 2011 §4, verbatim): positives are *"all ground truth
object windows"*; initial negatives are proposals with *"an overlap of 20% to 50%
with a positive example, unless they have more than 70% overlap with another
negative"*. Overlap is the PASCAL criterion (IoU), now implemented once in
`evaluation/iou.py`. Two ambiguities are documented rather than papered over:
the band endpoints are treated as **inclusive** (">70%" is strict), and the
**maximum** overlap over positives is thresholded — read literally, a window at
0.3 on one object and 0.7 on another would qualify as a negative, which is
plainly not intended. IJCV 2013 adds a cap ICCV lacks: *"we randomly drop half of
the negatives for the classes car, cat, dog and person"* to stay under 20,000.
VOC's `difficult` flag is unmentioned by both papers; the documented default
excludes difficult instances from positives *and* vetoes proposals sitting on
them, so they cannot become false negatives.

**Not implemented, deliberately:** the *fast approximate* test-time classification
of Maji, Berg & Malik that both papers use — `decision_function` computes the
**exact** expansion, and the code says so rather than claiming equivalence.

**Score ≠ priority.** `Proposal.priority` (Phase 6) is the Selective Search
ranking key `RND·i`, lower is better, no classifier involved.
`HIKSVMModel.decision_function` is a class margin, higher is better. A test pins
the distinction.

**Cost** — HIK pair `O(D)`, matrix `O(N·M·D)` (no inner-product shortcut exists),
training `O(N²·D)` for the Gram matrix plus the dual solve. That expense is the
papers' whole argument: ~2,000 selective-search windows instead of ~100,000
sliding-window locations is what makes a kernel this heavy affordable.

### Phase 11 — hard-negative mining and the detector

    initial model  ->  score every location of every negative image
                   ->  add the highest-scoring one per image
                   ->  retrain from scratch
                   ->  repeat (2 rounds, or until nothing new is found)

    test image     ->  proposals -> features -> class scores
                   ->  sort by score, drop >30% overlap with a better window

**Initial negative ≠ hard negative.** Phase 10 picks negatives by *geometry*
(20–50% overlap with a ground-truth box). Phase 11 picks them because the
*current classifier* is wrong about them — so the set changes every round.

**Mining rule** (ICCV 2011 §4, verbatim in IJCV 2013 §4): *"We apply the learned
models to the training set using the locations generated by our selective search.
For each negative image we add the highest scoring location."* — exactly one per
image, with **no score threshold** (a negative-scoring top location is still
added; `min_score` exists only as an ablation). Rounds: *"our models converge in
only two iterations"* is a reported observation, so the default is 2 **and**
mining stops early when a round yields nothing new.

**Retraining is from scratch** on positives + initial negatives + all accumulated
hard negatives. The papers say "retraining"; no warm start is described anywhere,
and calling it "resuming" would misdescribe it. Every round is checkpointed
(`initial.npz`, `round_01.npz`, …, `final.npz`) — history is kept, not
overwritten.

**Detector** (same section): *"the final model is applied to **all** locations
generated by our selective search. The windows are sorted by classifier score
while windows which have **more than 30% overlap** with a higher scoring window
are considered near-duplicates and are removed."* So: no top-N proposal budget
(the familiar "top 2000" is R-CNN-era, not this paper), no score cutoff (margins
are not probabilities, and AP needs the full list), suppression **per class**, and
strictly `> 0.30` — a pair at exactly 0.30 survives.

**Four scalars, four meanings** — kept apart in code and tests:
`Proposal.priority` (Phase 6 ranking, lower is better) · bag-of-words histogram
(not a score) · `Detection.score` (SVM margin, higher is better) · suppression
overlap (IoU). The detector ranks by classifier score **alone**; the proposal
priority rides along as provenance only.

**Fast HIK — now reproduced.** Both papers use *"the fast, approximate
classification strategy of [19]/[22]"* (Maji, Berg & Malik, CVPR 2008). Phase 10
left this out; Phase 11 implements it from the paper's eqs. (8)–(16):
`h(x) = Σ_i h_i(x_i) + b` with each `h_i` piecewise linear in the sorted
support-vector values. Three backends — `exact` (their §3.1, `O(D log S)`,
**numerically identical** to the kernel expansion, verified to 1e-15), and
`linear`/`constant` (their §3.2 uniform-spacing approximations, `O(D)`), whose
error is *bounded* by tests rather than asserted equal. The `O(D·S)` expansion
remains the correctness reference.

**Cost per round:** `O(Σ_images M·S·D)` to score plus `O(N²·D)` to refit — which
is why features are cached and only one example per image is kept.

### Phase 12 — the dataset, the protocol, and reproducibility

The eleven phases above are algorithms; this one is the machinery that turns them
into a number somebody else can reproduce.

    VOC XML ---> datasets/annotations.py ---> boxes [x1,y1,x2,y2)  |  the only XML parser
    proposals -> features -> SVMs -> detections -> evaluation/voc_ap.py -> AP, mAP
    every stage ---> fingerprinted cache + run directory (config, env, git, seed, timing)

**One coordinate conversion, in one place.** VOC boxes are 1-based inclusive; this
repository's are zero-based half-open. `datasets/annotations.py` is the only file
that parses VOC XML and the only place the conversion happens — an off-by-one here
would shift every IoU, training sample and AP in the project. The one-pixel case
is the test that pins it: VOC `[1,1,1,1]` ↔ internal `[0,0,1,1)`, round-trip. The
payoff is that `crop_image` is a plain slice, `image[y1:y2, x1:x2]`, with no
adjustment.

**The AP definition is a mode, not an assumption.** `AP_MODES = ("voc2007",
"area")`. VOC2007's 11-point interpolated AP is the one both papers report against,
and it is the default; the all-points definition used from VOC2010 gives *different
numbers on the same detections*, so it is named separately and never silently
substituted. Both are tested against hand-derived cases — one object of two found
at rank 1 gives exactly `6/11`, computed by hand in the test.

**Difficult objects are a three-way decision, not a filter.** A detection on a
difficult object is neither a true nor a false positive: it is removed from the
list entirely, and difficult objects are excluded from the recall denominator.
Dropping them from the ground truth instead would turn every such detection into a
false positive and depress AP — the opposite of "ignore".

**Nothing is fingerprint-free.** Every cached artifact stores the hash of the
configuration that produced it, and `check_fingerprint` *raises* on a mismatch
rather than warning: reusing features computed under a different vocabulary size
would produce a plausible, wrong number, which is worse than a crash. Fingerprints
cover only the settings that change the result — an output path or a worker count
does not invalidate hours of computation.

**No hidden global random state.** `set_global_seed` returns a generator instead of
seeding a global, because the randomised steps here — the proposal ranking's `RND`,
vocabulary sampling and k-means, IJCV's negative dropping — each take an explicit
seed. Seeding a hidden global would only obscure which component consumed which
numbers; the deterministic stages take no seed at all.

**The smoke path is separate and labelled.** `configs/voc07_smoke.yaml` and
`scripts/make_synthetic_voc.py` exist so the seven-stage chain can be exercised in
seconds with no download, and every stage of `scripts/run_smoke.sh` prints that its
numbers are not a reproduction. The integration tests drive the real entry points
over that synthetic dataset, so "it all connects" is checked by CI rather than
asserted here.

**`experiments/hog_vs_bow.py` prints that it cannot run.** HOG is not implemented
in this repository; the honest script is one that says so and exits non-zero.
