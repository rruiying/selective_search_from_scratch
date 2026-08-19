"""Paper experiments and the reproducibility runtime.

Each experiment loads a config, runs, and writes a self-describing run directory
(``config.json``, ``metrics.json``, ``environment.json``, ``timing.json``,
``figures/``) -- see :mod:`experiments.runtime`.  Experiment scripts orchestrate;
the algorithms live in the phase packages.

    proposal_recall            recall vs IoU, ABO/MABO
    proposal_count_vs_recall   recall vs number of proposals kept
    segmentation_quality       effect of the segmentation threshold k
    color_descriptor_ablation  diversification-axis ablation (colour/similarity/k)
    hard_negative_ablation     detection AP vs number of mining rounds
    full_voc_detection         the complete VOC 2007 detection run
    compare_to_paper           reproduced vs published numbers (user-supplied)
    hog_vs_bow                 NOT AVAILABLE -- see the module docstring
"""

from __future__ import annotations

from experiments.runtime import (
    RunDirectory,
    check_fingerprint,
    config_fingerprint,
    git_metadata,
    run_metadata,
    set_global_seed,
)

__all__ = [
    "RunDirectory",
    "check_fingerprint",
    "config_fingerprint",
    "git_metadata",
    "run_metadata",
    "set_global_seed",
]
