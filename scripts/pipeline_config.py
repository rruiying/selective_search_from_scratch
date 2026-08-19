"""Shared configuration loading for the pipeline scripts.

One place resolves a reproduction config (``configs/iccv2011.yaml``,
``configs/ijcv2013.yaml``, ``configs/voc07_smoke.yaml``, ...) into the typed
objects the phases expect, so no script re-derives a strategy grid or a pyramid
from raw YAML.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from recognition.spatial_pyramid import SpatialLevel, SpatialPyramid
from selective_search.pipeline import SelectiveSearchParameters
from selective_search.proposals import diversification_grid, parse_similarity_terms

__all__ = ["load_pipeline_config", "strategy_grid", "spatial_pyramid_from_config",
           "fingerprint_payload"]


def load_pipeline_config(path: str | Path) -> dict[str, Any]:
    """Load a reproduction configuration file."""
    config_path = Path(path)
    if not config_path.exists():
        raise SystemExit(f"config not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    config.setdefault("name", config_path.stem)
    return config


def strategy_grid(config: dict[str, Any]) -> list[SelectiveSearchParameters]:
    """Build the Selective Search diversification grid from a config.

    The grid is the cross product of colour spaces, segmentation thresholds and
    similarity subsets -- IJCV 2013 Section 3.2's three diversification axes.
    """
    settings = config.get("selective_search", {})
    grid = diversification_grid(
        settings.get("color_spaces", ["hsv"]),
        [float(k) for k in settings.get("ks", [100.0])],
        [parse_similarity_terms(spec) for spec in settings.get("similarities", ["C+T+S+F"])],
    )
    sigma = float(settings.get("sigma", 0.8))
    return [SelectiveSearchParameters.from_setting(setting, sigma=sigma) for setting in grid]


def spatial_pyramid_from_config(config: dict[str, Any]) -> SpatialPyramid:
    """Build the Phase 9 pyramid from ``recognition.spatial_divisions``."""
    divisions = config.get("recognition", {}).get("spatial_divisions", [1, 2, 3, 4])
    return SpatialPyramid(tuple(SpatialLevel(int(d), int(d)) for d in divisions))


def fingerprint_payload(config: dict[str, Any], stage: str) -> dict[str, Any]:
    """The algorithmically relevant slice of a config, for cache fingerprinting.

    Only settings that change the *result* are included: output directories,
    image counts and worker counts are excluded on purpose, so moving a cache or
    extending a run does not invalidate everything already computed.
    """
    selective = dict(config.get("selective_search", {}))
    recognition = dict(config.get("recognition", {}))
    if stage == "proposals":
        return {"stage": stage, "selective_search": selective}
    if stage == "features":
        return {"stage": stage, "selective_search": selective, "recognition": recognition}
    return {"stage": stage, "config": {k: v for k, v in config.items() if k != "dataset"}}
