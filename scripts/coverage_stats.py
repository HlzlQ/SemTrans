#!/usr/bin/env python3
"""
Test-suite statistics per benchmark task (reviewer concern #9).

Reports how many unit tests each benchmark task carries -- the coverage proxy
the paper reports alongside CA@1 -- as mean/median/min/max plus the full
distribution.  With ``--jacoco`` it additionally measures line/branch coverage
of each task's *reference* implementation under its own harness (JaCoCo agent),
which characterises the test suite itself.

::

    export PYTHONPATH="$PWD"

    python scripts/coverage_stats.py --benchmark humaneval_x \
        --humaneval_x_path evaluation_dataset/ZhipuAI/humaneval-x/data/java/data/humaneval.jsonl

    python scripts/coverage_stats.py --benchmark d2 --d2_path data/D2.jsonl \
        --output outputs/coverage/d2_test_counts.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from typing import List, Optional

from semtrans.utils.config import resolve_data_path
from semtrans.utils.humaneval_x import load_humaneval_x_java
from semtrans.utils.stats_utils import summarize_counts
from semtrans.utils.task_pool import build_task_pool, load_d2_records
from semtrans.utils.benchmarks import load_codenet, load_transcoder

_ASSERT = re.compile(r"\bassert\w*\s*\(")
# HumanEval-X harnesses collect boolean expressions via `s.<method>(...)` calls
# inside an Arrays.asList(...) instead of JUnit asserts.
_SOLUTION_CALL = re.compile(r"\bs\.\w+\s*\(")


def humaneval_x_test_counts(path: str, limit: Optional[int]) -> List[int]:
    """Count the test cases in each HumanEval-X Java harness."""
    counts = []
    for task in load_humaneval_x_java(path, limit=limit):
        calls = len(_SOLUTION_CALL.findall(task.java_test))
        counts.append(calls or len(_ASSERT.findall(task.java_test)))
    return counts


def d2_test_counts(path: str, limit: Optional[int]) -> List[int]:
    """Count the Python assertions each D2 task carries."""
    records = load_d2_records(path, limit=limit)
    # Reference validation is skipped: test counts describe the benchmark as
    # shipped, not only the reference-validated subset.
    tasks, _ = build_task_pool(records, validate_reference=False)
    return [len(task.get("python_tests", [])) for task in tasks]


def reference_coverage(args, path: str) -> Optional[dict]:
    """
    JaCoCo line/branch coverage of each task's reference under its harness.

    Args:
        args: Parsed CLI arguments.
        path: Resolved benchmark path.

    Returns:
        Aggregate coverage dict, or ``None`` when the benchmark has no Java
        reference implementation (d2, codenet).
    """
    from semtrans.utils.jacoco_coverage import jacoco_available, measure_coverage

    if args.benchmark == "humaneval_x":
        pairs = [
            (task.reference_solution(), task.java_test, task.task_id)
            for task in load_humaneval_x_java(path, limit=args.limit)
        ]
    elif args.benchmark == "transcoder":
        pairs = [
            (task["reference_code"], task["java_test"], task["id"])
            for task in load_transcoder(path, limit=args.limit)
        ]
    else:
        print(f"--jacoco: benchmark {args.benchmark} has no Java reference; skipped")
        return None

    if not jacoco_available(args.jacoco_agent, args.jacoco_cli):
        raise FileNotFoundError(
            "JaCoCo jars not found; download per semtrans/utils/jacoco_coverage.py"
        )

    measured, failures = [], []
    for index, (solution, harness, task_id) in enumerate(pairs):
        if index == 0 or (index + 1) % 25 == 0:
            print(f"  coverage {index + 1}/{len(pairs)}")
        try:
            measured.append(
                measure_coverage(
                    solution, harness,
                    agent_path=args.jacoco_agent, cli_path=args.jacoco_cli,
                )
            )
        except (RuntimeError, ValueError, OSError) as exc:
            failures.append({"id": task_id, "error": str(exc)[:300]})

    if not measured:
        return {"measured": 0, "failed": len(failures), "failures": failures}
    from semtrans.utils.stats_utils import mean_std

    line_mean, line_std = mean_std([m["line_rate"] for m in measured])
    branch_mean, branch_std = mean_std([m["branch_rate"] for m in measured])
    return {
        "measured": len(measured),
        "failed": len(failures),
        "line_rate": {
            "mean": line_mean, "std": line_std,
            "min": min(m["line_rate"] for m in measured),
            "max": max(m["line_rate"] for m in measured),
        },
        "branch_rate": {
            "mean": branch_mean, "std": branch_std,
            "min": min(m["branch_rate"] for m in measured),
            "max": max(m["branch_rate"] for m in measured),
        },
        "failures": failures[:20],
    }


def main(argv: Optional[List[str]] = None) -> int:
    """
    Run the coverage-statistics CLI.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(
        description="Per-task test-count statistics for a benchmark"
    )
    parser.add_argument("--benchmark", choices=["humaneval_x", "transcoder", "codenet", "d2"],
                        required=True)
    parser.add_argument(
        "--humaneval_x_path",
        default="evaluation_dataset/ZhipuAI/humaneval-x/data/java/data/humaneval.jsonl",
    )
    parser.add_argument("--d2_path", default="data/D2.jsonl")
    parser.add_argument("--transcoder_path", default="evaluation_dataset/TransCoder_cleaned")
    parser.add_argument("--codenet_path", default="evaluation_dataset/codenet")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--jacoco",
        action="store_true",
        help="Additionally measure line/branch coverage: run each task's "
        "reference Java implementation against its own harness under the "
        "JaCoCo agent (supported for humaneval_x and transcoder; d2/codenet "
        "have no Java reference). Jars: tools/jacoco/*.jar or "
        "SEMTRANS_JACOCO_AGENT/SEMTRANS_JACOCO_CLI.",
    )
    parser.add_argument("--jacoco_agent", default=None)
    parser.add_argument("--jacoco_cli", default=None)
    parser.add_argument("--output", default=None, help="Write the summary JSON here")
    args = parser.parse_args(argv)

    if args.benchmark == "humaneval_x":
        path = resolve_data_path(args.humaneval_x_path, kind="humaneval_x")
        counts = humaneval_x_test_counts(path, args.limit)
    elif args.benchmark in ("transcoder", "codenet"):
        path = resolve_data_path(getattr(args, f"{args.benchmark}_path"), kind=args.benchmark)
        if not path:
            raise FileNotFoundError(f"missing {args.benchmark} directory")
        loader = load_transcoder if args.benchmark == "transcoder" else load_codenet
        counts = [task["test_count"] for task in loader(path, limit=args.limit)]
    else:
        path = resolve_data_path(args.d2_path, kind="d2")
        counts = d2_test_counts(path, args.limit)

    if not counts:
        print("No tasks found.")
        return 1

    summary = summarize_counts(counts)
    summary["benchmark"] = args.benchmark
    summary["source"] = path
    summary["measurement"] = "test_suite_size_not_line_or_branch_coverage"
    summary["count_kind"] = (
        "stdin_stdout_files" if args.benchmark == "codenet"
        else "shipped_differential_cases" if args.benchmark == "transcoder"
        else "static_assertion_or_call_count"
    )

    print(f"Benchmark: {args.benchmark} ({summary['n']} tasks)")
    print(f"Tests per task: mean {summary['mean']:.2f}, median {summary['median']}, "
          f"min {summary['min']}, max {summary['max']}")
    print("Distribution (tests -> tasks):")
    for count, tasks_n in summary["distribution"].items():
        print(f"  {count:>4} -> {tasks_n}")

    if args.jacoco:
        coverage = reference_coverage(args, path)
        if coverage:
            summary["jacoco_coverage"] = coverage
            if coverage.get("measured"):
                line = coverage["line_rate"]
                branch = coverage["branch_rate"]
                print(
                    f"JaCoCo reference coverage ({coverage['measured']} tasks, "
                    f"{coverage['failed']} failed): "
                    f"line {line['mean'] * 100:.1f}% +/- {line['std'] * 100:.1f}, "
                    f"branch {branch['mean'] * 100:.1f}% +/- {branch['std'] * 100:.1f}"
                )

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)
        print(f"Summary written to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
