"""Compare reproduced metrics with published numbers.

The framework is here; the reference numbers must be supplied by the user in a
small YAML/JSON file **with a citation for every value**.  Nothing is hard-coded:
a table of "paper numbers" baked into source, without provenance and without a
run to compare against, is exactly the kind of unverifiable claim this repository
avoids.

Reference file format::

    source: "Uijlings et al., IJCV 2013, Table 4"
    metrics:
      mabo_fast: 0.799
      mabo_quality: 0.878

Usage
-----
    python -m experiments.compare_to_paper \\
        --reproduced outputs/experiments/proposal_recall/<run>/metrics.json \\
        --reference references/ijcv2013_table4.yaml \\
        --map mabo=mabo_quality
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from pathlib import Path as _Path

import yaml

sys.path.insert(0, str(_Path(__file__).resolve().parent.parent))


def _lookup(payload: dict, dotted: str) -> float | None:
    """Read ``a.b.c`` out of a nested dict."""
    current: object = payload
    for key in dotted.split("."):
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return float(current) if isinstance(current, (int, float)) else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reproduced", type=Path, required=True, help="metrics.json from a run")
    parser.add_argument("--reference", type=Path, required=True, help="YAML/JSON of paper numbers")
    parser.add_argument(
        "--map",
        action="append",
        default=None,
        metavar="REPRODUCED=REFERENCE",
        help="Pair a reproduced key with a reference key; repeatable",
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    with open(args.reproduced, "r", encoding="utf-8") as handle:
        reproduced = json.load(handle)
    with open(args.reference, "r", encoding="utf-8") as handle:
        reference = yaml.safe_load(handle) or {}

    source = reference.get("source")
    if not source:
        raise SystemExit(
            f"{args.reference} has no `source:` field. Every reference number needs a "
            "citation (paper, table/section) -- otherwise the comparison is unverifiable."
        )
    reference_metrics = reference.get("metrics", {})
    pairs = [pair.split("=", 1) for pair in (args.map or [])] or [
        (key, key) for key in reference_metrics
    ]

    print(f"reproduced : {args.reproduced}")
    print(f"reference  : {args.reference}")
    print(f"source     : {source}")
    print()
    print(f"{'metric':>26} {'reproduced':>12} {'paper':>10} {'difference':>12}")

    rows = []
    for reproduced_key, reference_key in pairs:
        ours = _lookup(reproduced, reproduced_key)
        theirs = reference_metrics.get(reference_key)
        if ours is None or theirs is None:
            print(f"{reproduced_key:>26} {'-' if ours is None else f'{ours:.4f}':>12} "
                  f"{'-' if theirs is None else f'{theirs:.4f}':>10} {'(missing)':>12}")
            continue
        difference = ours - float(theirs)
        rows.append(
            {
                "metric": reproduced_key,
                "reference_metric": reference_key,
                "reproduced": ours,
                "paper": float(theirs),
                "difference": difference,
            }
        )
        print(f"{reproduced_key:>26} {ours:12.4f} {float(theirs):10.4f} {difference:+12.4f}")

    payload = {"source": source, "reproduced_path": str(args.reproduced), "comparisons": rows}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
        print()
        print(f"comparison written to {args.output}")

    print()
    print("Differences are expected: see 'Known limitations' in the README for the")
    print("implementation gaps that separate this pipeline from the published systems.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
