"""Integration tests: cache fingerprinting, run metadata, and the smoke pipeline.

These run the **real** entry points over a tiny synthetic VOC dataset, so the
stages are exercised through the same interfaces a full run uses.  Nothing here
touches the network or the real 900 MB dataset.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from experiments.runtime import (
    RunDirectory,
    check_fingerprint,
    config_fingerprint,
    git_metadata,
    run_metadata,
    set_global_seed,
)
from scripts.make_synthetic_voc import make_synthetic_voc


# ----------------------------------------------------------------------
# Configuration fingerprints
# ----------------------------------------------------------------------


def test_fingerprint_is_stable_and_order_independent() -> None:
    first = config_fingerprint({"k": 100, "color_space": "hsv"})
    second = config_fingerprint({"color_space": "hsv", "k": 100})
    assert first == second
    assert len(first) == 12


def test_fingerprint_changes_with_the_values() -> None:
    assert config_fingerprint({"k": 100}) != config_fingerprint({"k": 300})


def test_check_fingerprint_allows_reuse_and_blocks_mixing(tmp_path) -> None:
    assert check_fingerprint("abc", "abc", tmp_path) is True
    with pytest.raises(ValueError, match="would mix experiments"):
        check_fingerprint("abc", "xyz", tmp_path)
    with pytest.raises(ValueError, match="no config fingerprint"):
        check_fingerprint(None, "abc", tmp_path)
    # --force always regenerates.
    assert check_fingerprint("abc", "xyz", tmp_path, force=True) is False


# ----------------------------------------------------------------------
# Run metadata
# ----------------------------------------------------------------------


def test_run_metadata_records_what_is_needed_to_reproduce() -> None:
    metadata = run_metadata({"k": 100}, seed=7)
    assert metadata["seed"] == 7
    assert metadata["config_fingerprint"] == config_fingerprint({"k": 100})
    assert "timestamp_utc" in metadata
    assert "python" in metadata["environment"]
    assert "available" in metadata["git"]


def test_git_metadata_never_raises(tmp_path) -> None:
    """A non-repository directory must degrade, not explode."""
    assert git_metadata(tmp_path)["available"] in ("true", "false")


def test_seed_helper_returns_an_independent_generator() -> None:
    first = set_global_seed(3).random(5)
    second = set_global_seed(3).random(5)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, set_global_seed(4).random(5))


def test_run_directory_layout(tmp_path) -> None:
    run = RunDirectory("demo", root=tmp_path, run_id="fixed")
    run.save_run({"k": 100}, {"score": 0.5}, seed=1)
    figure = run.figure_path("plot.png")
    figure.write_bytes(b"")

    assert (run.path / "config.json").exists()
    assert (run.path / "metrics.json").exists()
    assert (run.path / "environment.json").exists()
    assert figure.exists()
    with open(run.path / "metrics.json", "r", encoding="utf-8") as handle:
        assert json.load(handle) == {"score": 0.5}


def test_run_directory_serialises_numpy(tmp_path) -> None:
    run = RunDirectory("demo", root=tmp_path, run_id="numpy")
    run.write_json("metrics.json", {"array": np.arange(3), "scalar": np.float32(0.5)})
    with open(run.path / "metrics.json", "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    assert payload["array"] == [0, 1, 2]
    assert payload["scalar"] == pytest.approx(0.5)


# ----------------------------------------------------------------------
# The pipeline, end to end on synthetic data
# ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def synthetic_pipeline(tmp_path_factory):
    """Run proposals -> vocabulary -> features once, and share the result."""
    import yaml

    from scripts import extract_features, generate_proposals
    from training.build_vocabulary import main as build_vocabulary_main

    work = tmp_path_factory.mktemp("pipeline")
    voc_root = make_synthetic_voc(work / "VOC2007", num_images=4, seed=0)

    config = {
        "name": "test_smoke",
        "dataset": {
            "name": "SyntheticVOC",
            "root": str(voc_root),
            "train_split": "trainval",
            "test_split": "test",
        },
        "selective_search": {
            "color_spaces": ["hsv"],
            "ks": [300.0],
            "similarities": ["C+T+S+F"],
            "sigma": 0.8,
            "min_box_size": 0,
            "seed": 0,
        },
        "recognition": {
            "descriptors": ["sift"],
            "vocabulary_size": 8,
            "spatial_divisions": [1, 2],
            "dense_step": 8,
        },
        "training": {"hard_negative_rounds": 1, "C": 1.0, "classes": ["aeroplane", "person"]},
        "detection": {"suppression_overlap": 0.30, "max_proposals": 20, "metric": "voc2007"},
    }
    config_path = work / "config.yaml"
    with open(config_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle)

    proposals = work / "proposals"
    features = work / "features"
    vocabulary = work / "sift.npz"

    for split in ("trainval", "test"):
        generate_proposals.main(
            ["--config", str(config_path), "--split", split, "--cache-root", str(proposals)]
        )
    build_vocabulary_main(
        ["--image-dir", str(voc_root / "JPEGImages"), "--descriptor", "sift",
         "--size", "8", "--max-descriptors", "500", "--step", "8",
         "--output", str(vocabulary)]
    )
    for split in ("trainval", "test"):
        extract_features.main(
            ["--config", str(config_path), "--split", split,
             "--vocabulary", str(vocabulary),
             "--proposal-cache", str(proposals), "--cache-root", str(features),
             "--max-proposals", "20"]
        )
    return {
        "work": work,
        "config_path": config_path,
        "voc_root": voc_root,
        "proposals": proposals,
        "features": features,
    }


def test_proposal_cache_round_trip(synthetic_pipeline) -> None:
    cache = synthetic_pipeline["proposals"] / "SyntheticVOC" / "trainval"
    files = sorted(cache.glob("*.npz"))
    assert len(files) == 4
    with np.load(files[0], allow_pickle=False) as data:
        assert set(data.files) >= {
            "boxes", "priorities", "region_ids", "strategy_ids", "fingerprint"
        }
        assert data["boxes"].shape[1] == 4
        assert data["boxes"].shape[0] == data["priorities"].shape[0]
        # Ranked: priorities ascend (lower is better).
        assert np.all(np.diff(data["priorities"]) >= 0)
        assert str(data["fingerprint"])


def test_proposal_cache_is_reused_and_config_change_is_caught(synthetic_pipeline, tmp_path) -> None:
    import yaml

    from scripts import generate_proposals

    # Re-running with the same config reuses every entry.
    generate_proposals.main(
        ["--config", str(synthetic_pipeline["config_path"]), "--split", "trainval",
         "--cache-root", str(synthetic_pipeline["proposals"])]
    )

    # Changing an algorithmic parameter must not silently reuse the cache.
    with open(synthetic_pipeline["config_path"], "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["selective_search"]["ks"] = [50.0]
    changed = tmp_path / "changed.yaml"
    with open(changed, "w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle)

    with pytest.raises(ValueError, match="would mix experiments"):
        generate_proposals.main(
            ["--config", str(changed), "--split", "trainval",
             "--cache-root", str(synthetic_pipeline["proposals"])]
        )


def test_feature_cache_contract(synthetic_pipeline) -> None:
    cache = synthetic_pipeline["features"] / "SyntheticVOC" / "trainval"
    files = sorted(cache.glob("*.npz"))
    assert len(files) == 4
    with np.load(files[0], allow_pickle=False) as data:
        features = data["features"]
        assert features.dtype == np.float32  # never silently promoted to float64
        assert features.shape[0] == data["boxes"].shape[0]
        # 1 family x 5 cells (1x1 + 2x2) x 8 words
        assert features.shape[1] == 5 * 8
        assert data["is_ground_truth"].any()  # GT rows are encoded for training
        assert np.all(features >= 0.0)  # histogram features, required by the HIK


def test_full_smoke_pipeline_trains_detects_and_evaluates(synthetic_pipeline, tmp_path) -> None:
    """The whole chain, through the real entry points."""
    from scripts import evaluate_detection, run_detection, train_detector

    checkpoints = tmp_path / "svm"
    detections = tmp_path / "detections"
    metrics = tmp_path / "metrics.json"

    assert train_detector.main(
        ["--config", str(synthetic_pipeline["config_path"]), "--split", "trainval",
         "--feature-cache", str(synthetic_pipeline["features"]),
         "--output-dir", str(checkpoints)]
    ) == 0

    # Checkpoint history: the initial model and the final one are both kept.
    trained = [path.name for path in checkpoints.iterdir() if path.is_dir()]
    assert trained
    for class_name in trained:
        assert (checkpoints / class_name / "initial.npz").exists()
        assert (checkpoints / class_name / "final.npz").exists()

    assert run_detection.main(
        ["--config", str(synthetic_pipeline["config_path"]), "--split", "test",
         "--feature-cache", str(synthetic_pipeline["features"]),
         "--models", str(checkpoints), "--output-dir", str(detections)]
    ) == 0

    assert evaluate_detection.main(
        ["--config", str(synthetic_pipeline["config_path"]), "--split", "test",
         "--detections", str(detections), "--output", str(metrics)]
    ) == 0

    with open(metrics, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    assert 0.0 <= payload["results"]["mAP"] <= 1.0
    assert payload["results"]["mode"] == "voc2007"
    assert payload["metadata"]["config_fingerprint"]
    assert set(payload["results"]["per_class"]) == {"aeroplane", "person"}


def test_detection_output_is_machine_readable(synthetic_pipeline, tmp_path) -> None:
    """Detections are written as arrays and as VOC-format text, not only drawn."""
    from detection.bbox import from_voc
    from scripts import run_detection, train_detector

    checkpoints = tmp_path / "svm2"
    detections = tmp_path / "detections2"
    train_detector.main(
        ["--config", str(synthetic_pipeline["config_path"]), "--split", "trainval",
         "--feature-cache", str(synthetic_pipeline["features"]),
         "--output-dir", str(checkpoints)]
    )
    run_detection.main(
        ["--config", str(synthetic_pipeline["config_path"]), "--split", "test",
         "--feature-cache", str(synthetic_pipeline["features"]),
         "--models", str(checkpoints), "--output-dir", str(detections)]
    )

    directory = detections / "SyntheticVOC" / "test"
    npz_files = sorted(directory.glob("*.npz"))
    assert npz_files
    with np.load(npz_files[0], allow_pickle=False) as data:
        assert data["boxes"].shape[1] == 4
        assert data["scores"].shape[0] == data["boxes"].shape[0]
        assert np.all(np.diff(data["scores"]) <= 1e-12)  # ranked by score

    text_file = npz_files[0].with_suffix(".txt")
    assert text_file.exists()
    line = text_file.read_text().splitlines()[0].split()
    assert len(line) == 6  # image_id score xmin ymin xmax ymax
    # The text file uses VOC's 1-based inclusive convention.
    voc_box = np.array([[int(value) for value in line[2:]]], dtype=np.int32)
    assert from_voc(voc_box).shape == (1, 4)


def test_proposal_recall_experiment_writes_a_run(synthetic_pipeline, tmp_path) -> None:
    from experiments import proposal_recall

    assert proposal_recall.main(
        ["--config", str(synthetic_pipeline["config_path"]), "--split", "test",
         "--proposal-cache", str(synthetic_pipeline["proposals"]),
         "--output-root", str(tmp_path), "--no-plot"]
    ) == 0

    runs = list((tmp_path / "proposal_recall").iterdir())
    assert len(runs) == 1
    with open(runs[0] / "metrics.json", "r", encoding="utf-8") as handle:
        metrics = json.load(handle)
    assert 0.0 <= metrics["average_best_overlap"] <= 1.0
    assert "0.5" in metrics["recall"]
    assert (runs[0] / "environment.json").exists()
    assert (runs[0] / "timing.json").exists()
