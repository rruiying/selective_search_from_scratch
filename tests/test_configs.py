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
