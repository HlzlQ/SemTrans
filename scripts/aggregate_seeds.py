#!/usr/bin/env python3
"""
Aggregate per-seed evaluation metrics into mean +/- std (reviewer concern #7).

Point it at the ``*_metrics.json`` files produced by ``scripts/evaluate.py``
for the same method/benchmark across seeds, or at directories containing them::

    export PYTHONPATH="$PWD"

    python scripts/aggregate_seeds.py outputs/seed_runs/full \
        --metric ca@1 --output outputs/seed_runs/full_aggregate.json

    python scripts/aggregate_seeds.py run_s42_metrics.json run_s43_metrics.json
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from typing import Dict, List, Optional

from semtrans.utils.stats_utils import aggregate_metric


def _collect_metrics_files(paths: List[str]) -> List[str]:
    """Expand directories and globs in ``paths`` into metrics file paths."""
    files: List[str] = []
    for path in paths:
        if os.path.isdir(path):
            files.extend(
                sorted(glob.glob(os.path.join(path, "**", "*_metrics.json"),
                                 recursive=True))
            )
        elif any(char in path for char in "*?["):
            files.extend(sorted(glob.glob(path, recursive=True)))
        elif os.path.isfile(path):
            files.append(path)
        else:
            print(f"warning: no metrics found at {path}", file=sys.stderr)
    return files


def validate_run_group(records: List[Dict]) -> None:
    """Reject mixed tasks/protocols and repeated seeds before aggregation."""
    if len(records) < 2:
        return
    for key in ("benchmark", "method", "task_set_sha256", "task_content_sha256", "seed"):
        if any(key not in record for record in records):
            raise ValueError(f"all metric files must contain {key!r}; rerun evaluations")
    for key in ("benchmark", "method", "task_set_sha256", "task_content_sha256"):
        values = {record[key] for record in records}
        if len(values) != 1:
            raise ValueError(f"cannot aggregate runs with different {key} values")
    seeds = [record["seed"] for record in records]
    if len(set(seeds)) != len(seeds):
        raise ValueError("cannot aggregate duplicate seeds")


def main(argv: Optional[List[str]] = None) -> int:
    """
    Run the aggregation CLI.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(
        description="Aggregate per-seed metrics into mean +/- std"
    )
    parser.add_argument("paths", nargs="+",
                        help="Metrics JSON files, directories or glob patterns")
    parser.add_argument("--metric", default="ca@1",
                        help="Metric to aggregate (default: ca@1)")
    parser.add_argument("--output", default=None,
                        help="Write the summary JSON here")
    args = parser.parse_args(argv)

    files = _collect_metrics_files(args.paths)
    if not files:
        print("No metrics files found.")
        return 1

    records: List[Dict] = []
    for path in files:
        with open(path, "r", encoding="utf-8") as handle:
            record = json.load(handle)
        record["__file__"] = path
        records.append(record)

    try:
        validate_run_group(records)
    except ValueError as exc:
        parser.error(str(exc))

    summary = aggregate_metric(records, key=args.metric)
    summary["files"] = files

    print(f"Aggregated {summary['n']} runs of {args.metric}:")
    for record in records:
        value = record.get(args.metric)
        label = record.get("__file__", "?")
        print(f"  {value if value is None else f'{value * 100:.2f}%'}  {label}")
    print(f"mean +/- std: {summary['mean'] * 100:.2f}% +/- {summary['std'] * 100:.2f}%"
          f"  (min {summary['min'] * 100:.2f}%, max {summary['max'] * 100:.2f}%)")

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print(f"Summary written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
