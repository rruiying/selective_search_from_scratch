"""Run directories, configuration fingerprints and reproducibility metadata.

Every script and experiment records enough to explain a number after the fact:
the configuration it ran with, the code it ran from, the machine it ran on, and
the seed it used.  A cached artifact carries the fingerprint of the configuration
that produced it, so it can never be silently reused under settings that would
have produced something else.

Layout of a run directory::

    outputs/experiments/<experiment>/<run-id>/
        config.json        the resolved configuration
        metrics.json       the experiment's numbers
        environment.json   platform, library versions, git state, seed
        timing.json        per-stage wall-clock seconds
        figures/           plots, if any
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.timing import StageTimer, environment_summary

__all__ = [
    "config_fingerprint",
    "git_metadata",
    "run_metadata",
    "RunDirectory",
    "check_fingerprint",
    "set_global_seed",
]


def config_fingerprint(config: Any, length: int = 12) -> str:
    """A stable short hash of the algorithmically relevant configuration.

    The configuration is serialised as sorted JSON, so key order and formatting
    cannot change the fingerprint while values can.  Callers pass only the
    settings that affect the result -- an output path or a worker count must not
    invalidate a cache, while a segmentation ``k`` or a vocabulary size must.

    Parameters
    ----------
    config : any JSON-serialisable object
    length : int
        Hex characters to keep.

    Returns
    -------
    str
        e.g. ``"3f9a1c0b2d44"``.
    """
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:length]


def git_metadata(repository: str | Path = ".") -> dict[str, str]:
    """Commit hash and dirty flag, or ``{"available": "false"}``.

    IMPLEMENTATION NOTE:
        Failure to read git metadata never breaks a run -- an exported tarball or
        a container without ``git`` is a perfectly normal way to run this code.
    """
    def _run(*arguments: str) -> str | None:
        try:
            output = subprocess.run(
                ["git", *arguments],
                cwd=str(repository),
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):  # pragma: no cover - env dependent
            return None
        return output.stdout.strip() if output.returncode == 0 else None

    commit = _run("rev-parse", "HEAD")
    if commit is None:
        return {"available": "false"}
    status = _run("status", "--porcelain")
    return {
        "available": "true",
        "commit": commit,
        "dirty": "true" if status else "false",
        "branch": _run("rev-parse", "--abbrev-ref", "HEAD") or "unknown",
    }


def run_metadata(config: Any, seed: int | None = None) -> dict[str, Any]:
    """Assemble the full reproducibility record for a run."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config_fingerprint": config_fingerprint(config),
        "seed": seed,
        "git": git_metadata(),
        "environment": environment_summary(),
    }


def set_global_seed(seed: int) -> np.random.Generator:
    """Return the run's seeded generator.

    IMPLEMENTATION NOTE:
        There is deliberately **no** global mutable random state here.  The
        randomised steps of this pipeline each take an explicit seed --
        the proposal ranking's ``RND`` (Phase 6), vocabulary descriptor sampling
        and k-means (Phase 8), IJCV's negative dropping (Phase 10) and any
        experiment subsampling -- so seeding a hidden global would only make it
        harder to see which component consumed which numbers.  Deterministic
        stages (segmentation, grouping, assignment) are not seeded at all.
    """
    return np.random.default_rng(seed)


class RunDirectory:
    """A timestamped output directory for one experiment run.

    Parameters
    ----------
    experiment : str
        Experiment name; becomes a directory under ``root``.
    root : str or Path
        Defaults to ``outputs/experiments``.
    run_id : str or None
        Defaults to a UTC timestamp, so runs never overwrite each other.
    """

    def __init__(
        self,
        experiment: str,
        root: str | Path = "outputs/experiments",
        run_id: str | None = None,
    ) -> None:
        self.experiment = experiment
        self.run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        self.path = Path(root) / experiment / self.run_id
        self.figures = self.path / "figures"
        self.path.mkdir(parents=True, exist_ok=True)

    def write_json(self, name: str, payload: Any) -> Path:
        """Write a JSON file into the run directory."""
        destination = self.path / name
        with open(destination, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, default=_json_default)
        return destination

    def save_run(
        self,
        config: Any,
        metrics: Any,
        *,
        seed: int | None = None,
        timer: StageTimer | None = None,
    ) -> Path:
        """Write ``config.json``, ``metrics.json``, ``environment.json`` (and timing)."""
        self.write_json("config.json", config)
        self.write_json("metrics.json", metrics)
        self.write_json("environment.json", run_metadata(config, seed))
        if timer is not None:
            self.write_json("timing.json", timer.to_dict())
        return self.path

    def figure_path(self, name: str) -> Path:
        """Path for a figure, creating ``figures/`` on first use."""
        self.figures.mkdir(parents=True, exist_ok=True)
        return self.figures / name

    def describe(self) -> str:
        """One-line summary."""
        return f"run {self.experiment}/{self.run_id} -> {self.path}"


def check_fingerprint(
    cached: str | None, current: str, path: str | Path, *, force: bool = False
) -> bool:
    """Decide whether a cached artifact may be reused.

    Parameters
    ----------
    cached : str or None
        Fingerprint stored with the artifact, or ``None`` if it has none.
    current : str
        Fingerprint of the configuration now in effect.
    path : str or Path
        Only used in the message.
    force : bool
        When ``True``, never reuse.

    Returns
    -------
    bool
        ``True`` if the artifact may be reused.

    Raises
    ------
    ValueError
        When the fingerprints differ and ``force`` is not set -- silently mixing
        artifacts from two configurations is the one outcome worth failing on.
    """
    if force:
        return False
    if cached is None:
        raise ValueError(
            f"{path} has no config fingerprint (written by an older version?). "
            "Re-generate it, or pass --force to overwrite."
        )
    if cached != current:
        raise ValueError(
            f"{path} was produced with config fingerprint {cached} but the current "
            f"configuration is {current}. Pass --force to regenerate, or point the "
            "cache at a different directory; reusing it would mix experiments."
        )
    return True


def _json_default(value: Any) -> Any:
    """Make NumPy scalars/arrays JSON-serialisable."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serialisable")
