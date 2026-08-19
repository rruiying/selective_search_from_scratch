"""Tests that pin down the two intended Phase 1 configurations.

Configuration A (``configs/segmentation_fh_paper.yaml``) must stay faithful to
Felzenszwalb & Huttenlocher, IJCV 2004: Algorithm 1 only, and the colour
handling the paper itself prefers.

Configuration B (``configs/segmentation.yaml``) is the Selective Search pipeline
setting and is allowed to deviate -- but only deliberately, which is what these
tests guard.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from segmentation.felzenszwalb import COLOR_HANDLING_MODES, segment_image
from segmentation.gaussian import BORDER_MODES
from segmentation.graph import EDGE_WEIGHT_FUNCTIONS

CONFIG_DIR = Path(__file__).resolve().parent.parent / "configs"
PAPER_CONFIG = CONFIG_DIR / "segmentation_fh_paper.yaml"
PIPELINE_CONFIG = CONFIG_DIR / "segmentation.yaml"


def _load(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


@pytest.mark.parametrize("path", [PAPER_CONFIG, PIPELINE_CONFIG])
def test_config_values_are_valid_arguments(path: Path) -> None:
    config = _load(path)
    gaussian = config["gaussian"]
    felzenszwalb = config["felzenszwalb"]

    assert gaussian["border_mode"] in BORDER_MODES
    assert felzenszwalb["connectivity"] in (4, 8)
    assert felzenszwalb["edge_weight"] in EDGE_WEIGHT_FUNCTIONS
    assert felzenszwalb["color_handling"] in COLOR_HANDLING_MODES
    assert felzenszwalb["min_size"] >= 0

    # The config must be directly usable as keyword arguments.
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    result = segment_image(
        image,
        sigma=gaussian["sigma"],
        truncate=gaussian["truncate"],
        border_mode=gaussian["border_mode"],
        k=felzenszwalb["k"],
        min_size=felzenszwalb["min_size"],
        connectivity=felzenszwalb["connectivity"],
        edge_weight=felzenszwalb["edge_weight"],
        color_handling=felzenszwalb["color_handling"],
    )
    assert result.label_map.shape == (8, 8)


def test_paper_config_is_algorithm_1_only() -> None:
    """No minimum-size post-processing may leak into the paper-faithful config."""
    config = _load(PAPER_CONFIG)
    assert config["felzenszwalb"]["min_size"] == 0


def test_paper_config_uses_the_papers_own_colour_strategy() -> None:
    """IJCV 2004 Section 5 intersects the three colour-plane segmentations."""
    config = _load(PAPER_CONFIG)
    assert config["felzenszwalb"]["color_handling"] == "per_channel_intersection"
    assert config["gaussian"]["sigma"] == 0.8
    assert config["felzenszwalb"]["connectivity"] == 8


def test_pipeline_config_deviates_only_where_documented() -> None:
    """Configuration B may differ from the paper, but each difference is marked."""
    config = _load(PIPELINE_CONFIG)
    text = PIPELINE_CONFIG.read_text(encoding="utf-8")

    if config["felzenszwalb"]["min_size"] > 0:
        assert "[NOT IN PAPER]" in text
    if config["felzenszwalb"]["color_handling"] == "single_graph":
        assert "single_graph" in text and "[REF]" in text


# ----------------------------------------------------------------------
# Phase 3: configs/selective_search.yaml
# ----------------------------------------------------------------------

SELECTIVE_SEARCH_CONFIG = CONFIG_DIR / "selective_search.yaml"


def test_selective_search_config_matches_the_paper_constants() -> None:
    """IJCV 2013 Sec. 3.2 fixes 25 colour bins, 8 orientations, 10 bins, sigma = 1."""
    from selective_search.color_hist import COLOR_HISTOGRAM_BINS
    from selective_search.texture_hist import (
        TEXTURE_BINS_PER_ORIENTATION,
        TEXTURE_ORIENTATIONS,
        TEXTURE_SIGMA,
    )

    config = _load(SELECTIVE_SEARCH_CONFIG)
    assert config["color_hist"]["bins"] == COLOR_HISTOGRAM_BINS == 25
    assert config["texture"]["orientations"] == TEXTURE_ORIENTATIONS == 8
    assert config["texture"]["bins_per_orientation"] == TEXTURE_BINS_PER_ORIENTATION == 10
    assert config["texture"]["sigma"] == TEXTURE_SIGMA == 1.0


def test_selective_search_config_names_a_supported_colour_space() -> None:
    from selective_search.color_space import COLOR_SPACES

    config = _load(SELECTIVE_SEARCH_CONFIG)
    assert config["color_space"] in COLOR_SPACES


def test_selective_search_config_descriptor_dimensions() -> None:
    """The configured parameters must give the paper's n = 75 and n = 240."""
    from selective_search.color_hist import color_histogram_dimension
    from selective_search.color_space import num_channels
    from selective_search.texture_hist import texture_histogram_dimension

    config = _load(SELECTIVE_SEARCH_CONFIG)
    channels = num_channels(config["color_space"])
    assert channels == 3  # the default space is a three-channel one
    assert color_histogram_dimension(channels, config["color_hist"]["bins"]) == 75
    assert (
        texture_histogram_dimension(
            channels,
            config["texture"]["orientations"],
            config["texture"]["bins_per_orientation"],
        )
        == 240
    )


def test_project_decisions_are_marked_in_the_config_file() -> None:
    """Every non-paper choice in the Phase 3 config carries a provenance tag."""
    text = SELECTIVE_SEARCH_CONFIG.read_text(encoding="utf-8")
    assert "[PAPER]" in text
    assert "[PROJECT]" in text
    assert "orientation_span_degrees" in text


# ----------------------------------------------------------------------
# Phase 4: similarity strategy configuration
# ----------------------------------------------------------------------


def test_similarity_config_builds_a_valid_strategy() -> None:
    """The configured terms must map onto a SimilarityStrategy unchanged."""
    from selective_search.similarity import SimilarityStrategy

    config = _load(SELECTIVE_SEARCH_CONFIG)["similarity"]
    strategy = SimilarityStrategy(
        color=config["color"],
        texture=config["texture"],
        size=config["size"],
        fill=config["fill"],
        paper=config["paper"],
    )
    assert strategy.active_terms
    assert strategy.maximum == float(len(strategy.active_terms))


def test_similarity_config_names_a_supported_paper() -> None:
    from selective_search.similarity import PAPERS

    config = _load(SELECTIVE_SEARCH_CONFIG)["similarity"]
    assert config["paper"] in PAPERS


def test_similarity_config_default_is_the_papers_full_combination() -> None:
    """IJCV 2013 Sec. 5.1.2 favours combining as many diverse sources as possible."""
    config = _load(SELECTIVE_SEARCH_CONFIG)["similarity"]
    assert config["paper"] == "ijcv2013"
    assert all(config[term] for term in ("color", "texture", "size", "fill"))


# ----------------------------------------------------------------------
# Phase 6: proposal and diversification configuration
# ----------------------------------------------------------------------


def test_proposal_config_fields() -> None:
    config = _load(SELECTIVE_SEARCH_CONFIG)["proposal"]
    assert isinstance(config["remove_duplicates"], bool)
    assert config["min_box_size"] >= 0
    assert isinstance(config["seed"], int)
    # The reference's VOC protocol filters boxes narrower/shorter than 20 px.
    assert config["min_box_size"] == 20


def test_diversification_config_matches_paper_table_4() -> None:
    """IJCV 2013 Table 4: 1, 8 and 80 variants for Single, Fast and Quality."""
    from selective_search.color_space import COLOR_SPACES
    from selective_search.proposals import diversification_grid, parse_similarity_terms

    config = _load(SELECTIVE_SEARCH_CONFIG)["diversification"]
    expected_counts = {"single": 1, "fast": 8, "quality": 80}
    for name, expected in expected_counts.items():
        setting = config[name]
        assert all(space in COLOR_SPACES for space in setting["color_spaces"])
        grid = diversification_grid(
            setting["color_spaces"],
            [float(k) for k in setting["ks"]],
            [parse_similarity_terms(spec) for spec in setting["similarities"]],
        )
        assert len(grid) == expected, f"{name} should have {expected} variants"


def test_diversification_similarity_shorthands_are_parseable() -> None:
    from selective_search.proposals import parse_similarity_terms

    config = _load(SELECTIVE_SEARCH_CONFIG)["diversification"]
    for setting in config.values():
        for spec in setting["similarities"]:
            strategy = parse_similarity_terms(spec)
            assert strategy.active_terms
    assert parse_similarity_terms("C+T+S+F").active_terms == ("color", "texture", "size", "fill")


# ----------------------------------------------------------------------
# Phase 7: recognition descriptor configuration
# ----------------------------------------------------------------------

RECOGNITION_CONFIG = CONFIG_DIR / "recognition.yaml"


def test_recognition_config_matches_the_sift_constants() -> None:
    """Lowe IJCV 2004 Sec. 6.1: 4x4 cells, 8 bins, 16x16 support, 0.2 clip."""
    from recognition.dense_sift import (
        SIFT_CLIP_VALUE,
        SIFT_ORIENTATION_BINS,
        SIFT_SPATIAL_CELLS,
        SIFT_SUPPORT_SIZE,
    )

    config = _load(RECOGNITION_CONFIG)["dense_sift"]
    assert config["spatial_cells"] == SIFT_SPATIAL_CELLS == 4
    assert config["orientation_bins"] == SIFT_ORIENTATION_BINS == 8
    assert config["support_size"] == SIFT_SUPPORT_SIZE == 16
    assert config["clip_value"] == SIFT_CLIP_VALUE == 0.2
    # ICCV 2011: "descriptors at each pixel"; IJCV 2013: "a single scale (sigma = 1.2)".
    assert config["step"] == 1
    assert config["sigma"] == 1.2


def test_recognition_config_descriptor_types() -> None:
    from recognition.color_sift import DESCRIPTOR_TYPES

    config = _load(RECOGNITION_CONFIG)["descriptors"]
    assert set(config) == {"sift", "opponent_sift", "rgb_sift"}
    assert len(DESCRIPTOR_TYPES) == 3


def test_recognition_config_is_usable_as_keyword_arguments() -> None:
    import numpy as np

    from recognition.color_sift import extract_descriptors

    config = _load(RECOGNITION_CONFIG)["dense_sift"]
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    result = extract_descriptors(
        image,
        "sift",
        step=config["step"],
        support_size=config["support_size"],
        cells=config["spatial_cells"],
        orientation_bins=config["orientation_bins"],
        clip_value=config["clip_value"],
        sigma=config["sigma"],
    )
    assert result.dimension == 128


def test_spatial_pyramid_config_reproduces_the_papers_feature_length() -> None:
    """IJCV 2013 Sec. 4: 1x1 + 2x2 + 3x3 + 4x4 cells, 4000 words, 3 descriptors
    -> "a total feature vector length of 360,000"."""
    config = _load(RECOGNITION_CONFIG)["spatial_pyramid"]
    cells = sum(division**2 for division in config["divisions"])
    assert cells == 30
    assert 4000 * cells * 3 == 360_000


# ----------------------------------------------------------------------
# Phase 8: vocabulary and bag-of-words configuration
# ----------------------------------------------------------------------


def test_vocabulary_config_matches_the_paper_protocol() -> None:
    """ICCV 2011: 4,096 words. TPAMI 2010: k-means over 200,000 sampled descriptors."""
    from recognition.vocabulary import (
        CLUSTERING_METHODS,
        ICCV2011_VOCABULARY_SIZE,
        VOCABULARY_SAMPLE_SIZE,
    )

    config = _load(RECOGNITION_CONFIG)["vocabulary"]
    assert config["size"] == ICCV2011_VOCABULARY_SIZE == 4096
    assert config["max_descriptors"] == VOCABULARY_SAMPLE_SIZE == 200_000
    assert config["method"] in CLUSTERING_METHODS
    assert isinstance(config["seed"], int)


def test_bag_of_words_config_matches_the_paper() -> None:
    """TPAMI 2010: hard assignment, feature vector normalised to sum to 1."""
    from recognition.bow import BOW_NORMALIZATIONS

    config = _load(RECOGNITION_CONFIG)["bag_of_words"]
    assert config["normalize"] == "l1"
    assert config["normalize"] in BOW_NORMALIZATIONS
    assert config["assignment"] == "hard"


def test_vocabulary_config_is_usable_as_keyword_arguments() -> None:
    import numpy as np

    from recognition.vocabulary import build_vocabulary

    config = _load(RECOGNITION_CONFIG)["vocabulary"]
    descriptors = np.random.default_rng(0).random((40, 5)).astype(np.float32)
    vocabulary = build_vocabulary(
        descriptors,
        size=8,  # the configured 4096 needs 4096+ descriptors; the rest is as configured
        descriptor_type="sift",
        method=config["method"],
        seed=config["seed"],
        n_init=config["n_init"],
    )
    assert vocabulary.size == 8


# ----------------------------------------------------------------------
# Phase 9: spatial pyramid configuration
# ----------------------------------------------------------------------


def test_spatial_pyramid_config_matches_the_ijcv_layout() -> None:
    """IJCV 2013 Sec. 4: 1x1, 2x2, 3x3, 4x4 -> 30 cells, normalised per cell."""
    from recognition.spatial_pyramid import IJCV2013_PYRAMID

    config = _load(RECOGNITION_CONFIG)["spatial_pyramid"]
    assert config["divisions"] == [1, 2, 3, 4]
    assert config["levels"] == len(config["divisions"]) == IJCV2013_PYRAMID.num_levels
    assert sum(d**2 for d in config["divisions"]) == IJCV2013_PYRAMID.num_cells == 30
    assert config["normalize"] == "l1"
    # TPAMI 2010 eq. (20): weights belong to the kernel, not the feature vector.
    assert config["apply_cell_weights_in_feature"] is False


def test_published_configurations_reproduce_the_reported_dimensions() -> None:
    """IJCV: 3 x 4,000 x 30 = 360,000 (stated). ICCV: 3 x 4,096 x 30 (inferred)."""
    from recognition.spatial_pyramid import SpatialLevel, SpatialPyramid, total_feature_dimension

    config = _load(RECOGNITION_CONFIG)["published_configurations"]
    expected = {"ijcv2013": 360_000, "iccv2011": 368_640}
    for name, setting in config.items():
        pyramid = SpatialPyramid(tuple(SpatialLevel(d, d) for d in setting["divisions"]))
        dimension = total_feature_dimension(
            pyramid, setting["vocabulary_size"], len(setting["descriptor_types"])
        )
        assert dimension == expected[name], name


def test_published_configurations_differ_in_vocabulary_size_only() -> None:
    config = _load(RECOGNITION_CONFIG)["published_configurations"]
    assert config["iccv2011"]["vocabulary_size"] == 4096
    assert config["ijcv2013"]["vocabulary_size"] == 4000
    assert config["iccv2011"]["divisions"] == config["ijcv2013"]["divisions"]


# ----------------------------------------------------------------------
# Phase 10: classifier and training-sample configuration
# ----------------------------------------------------------------------


def test_classifier_config_is_the_papers_kernel() -> None:
    """ICCV 2011 Sec. 4: an SVM with a histogram intersection kernel."""
    config = _load(RECOGNITION_CONFIG)["classifier"]
    assert config["type"] == "hik_svm"
    assert config["kernel"] == "histogram_intersection"
    # TPAMI 2010 eq. (20): the pyramid weights are applied in the kernel.
    assert config["weight_kernel_by_spatial_cells"] is True
    # The fast approximate test-time strategy of Maji et al. is NOT implemented.
    assert config["fast_approximate_classification"] is False


def test_training_sample_config_matches_the_paper_thresholds() -> None:
    """ICCV 2011 Sec. 4: 20-50% overlap band, >70% near-duplicate rejection."""
    from training.sample_training_regions import (
        IJCV_MAX_NEGATIVES_PER_CLASS,
        IJCV_SUBSAMPLED_CLASSES,
        NEGATIVE_DUPLICATE_OVERLAP,
        NEGATIVE_OVERLAP_HIGH,
        NEGATIVE_OVERLAP_LOW,
    )

    config = _load(RECOGNITION_CONFIG)["training_samples"]
    assert config["positives"] == "ground_truth"
    assert config["negative_overlap_low"] == NEGATIVE_OVERLAP_LOW == 0.20
    assert config["negative_overlap_high"] == NEGATIVE_OVERLAP_HIGH == 0.50
    assert config["negative_duplicate_overlap"] == NEGATIVE_DUPLICATE_OVERLAP == 0.70
    # IJCV-only cap, absent from ICCV 2011.
    assert config["ijcv_max_negatives_per_class"] == IJCV_MAX_NEGATIVES_PER_CLASS
    assert tuple(config["ijcv_subsampled_classes"]) == IJCV_SUBSAMPLED_CLASSES


def test_training_sample_config_is_usable_as_keyword_arguments() -> None:
    import numpy as np

    from training.sample_training_regions import GroundTruthObject, select_training_regions

    config = _load(RECOGNITION_CONFIG)["training_samples"]
    objects = [GroundTruthObject(np.array([0, 0, 10, 10]), "cat")]
    proposals = np.array([[0, 0, 5, 10]], dtype=np.int32)
    training_set = select_training_regions(
        objects,
        proposals,
        "cat",
        include_difficult=config["include_difficult_positives"],
        exclude_difficult_from_negatives=config["exclude_difficult_from_negatives"],
        overlap_low=config["negative_overlap_low"],
        overlap_high=config["negative_overlap_high"],
        duplicate_overlap=config["negative_duplicate_overlap"],
    )
    assert training_set.num_positives == 1
    assert training_set.num_negatives == 1


def test_every_package_imports_standalone() -> None:
    """Regression guard: `import detection` used to fail on a circular import.

    detection.bbox needs selective_search.region while selective_search.proposals
    needs detection.bbox, so a module-level import made whichever package was
    imported second see a partially-initialised module.
    """
    import importlib

    for package in (
        "detection",
        "evaluation",
        "recognition",
        "segmentation",
        "selective_search",
        "training",
        "visualization",
    ):
        importlib.import_module(package)


# ----------------------------------------------------------------------
# Phase 11: mining and detection configuration
# ----------------------------------------------------------------------

TRAIN_VOC07_CONFIG = CONFIG_DIR / "train_voc07.yaml"


def test_mining_config_matches_the_paper_rules() -> None:
    """ICCV 2011 §4: one highest-scoring location per negative image; the papers
    report convergence "in only two iterations"."""
    from training.retrain_svm import PAPER_MINING_ROUNDS

    config = _load(TRAIN_VOC07_CONFIG)["hard_negative_mining"]
    assert config["rounds"] == PAPER_MINING_ROUNDS == 2
    assert config["max_negatives_per_image"] == 1
    assert config["min_score"] is None  # the papers impose no score condition
    assert config["retrain_from_scratch"] is True


def test_detection_config_matches_the_paper_rules() -> None:
    """ICCV 2011 §4: all locations, sorted by score, >30% overlap suppressed."""
    from detection.duplicate_removal import DETECTION_OVERLAP_THRESHOLD

    config = _load(TRAIN_VOC07_CONFIG)["detection"]
    assert config["max_proposals"] is None  # "applied to all locations"
    assert config["suppression_overlap"] == DETECTION_OVERLAP_THRESHOLD == 0.30
    assert config["suppression_per_class"] is True
    assert config["min_score"] is None  # margins, not probabilities


def test_detection_inference_mode_is_a_known_backend() -> None:
    from recognition.fast_hik import FAST_HIK_MODES

    config = _load(TRAIN_VOC07_CONFIG)["detection"]
    assert config["inference"] in ("exact", "additive_exact", *FAST_HIK_MODES)
    assert config["approximate_bins"] >= 2
