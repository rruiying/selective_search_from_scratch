# Selective Search From Scratch

From-scratch reproduction of the traditional object-recognition pipeline based on:

1. Felzenszwalb & Huttenlocher:
   Efficient Graph-Based Image Segmentation, IJCV 2004.

2. van de Sande et al.:
   Segmentation as Selective Search for Object Recognition, ICCV 2011.

3. Uijlings et al.:
   Selective Search for Object Recognition, IJCV 2013.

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

## Implementation status

| Phase | Modules | Status |
| --- | --- | --- |
| 1. Graph-based initial segmentation | `segmentation/` | implemented + tested |
| 2-10. Regions, grouping, proposals, recognition, detection, evaluation | everything else | not started |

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
    make lint     # ruff check . && mypy segmentation
