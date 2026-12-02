#!/usr/bin/env python3
"""Measure reference-only C++/Python coverage and CodeNet source coverage."""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from semtrans.utils.benchmarks import load_codenet
from semtrans.utils.cpp_benchmarks import (
    load_codenet_cpp,
    load_humaneval_x_python_to_cpp,
    load_transcoder_cpp,
)
from semtrans.utils.jacoco_coverage import measure_stdio_coverage
from semtrans.utils.python_benchmarks import (
    load_codenet_java_to_python,
    load_humaneval_x_java_to_python,
    load_transcoder_java_to_python,
)
from semtrans.utils.stats_utils import mean_std, summarize_counts


def _rate(covered: int, total: int) -> float:
    """Match the existing JaCoCo convention when no branch/line exists."""
    return covered / total if total else 1.0


def parse_gcov_report(
    archive: Path, source_name: str, reference_end_line: int
) -> Dict[str, object]:
    """Read gcov JSON and retain only lines in the reference source region."""
    with gzip.open(archive, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    source = next(
        (item for item in payload.get("files", []) if item.get("file") == source_name),
        None,
    )
    if source is None:
        raise ValueError(f"gcov report has no source named {source_name!r}")
    lines = [
        item for item in source.get("lines", [])
        if int(item["line_number"]) <= reference_end_line
    ]
    branches = [branch for line in lines for branch in line.get("branches", [])]
    line_covered = sum(int(line.get("count", 0)) > 0 for line in lines)
    branch_covered = sum(int(branch.get("count", 0)) > 0 for branch in branches)
    return {
        "line_covered": line_covered,
        "line_total": len(lines),
        "line_rate": _rate(line_covered, len(lines)),
        "branch_covered": branch_covered,
        "branch_total": len(branches),
        "branch_rate": _rate(branch_covered, len(branches)),
    }


def parse_coverage_py_report(
    path: Path, source_name: str, reference_end_line: int
) -> Dict[str, object]:
    """Read coverage.py JSON and exclude test-driver statements and arcs."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    source = payload.get("files", {}).get(source_name)
    if source is None:
        raise ValueError(f"coverage.py report has no source named {source_name!r}")
    executed = {
        int(line) for line in source.get("executed_lines", [])
        if int(line) <= reference_end_line
    }
    missing = {
        int(line) for line in source.get("missing_lines", [])
        if int(line) <= reference_end_line
    }
    executed_branches = {
        tuple(map(int, arc)) for arc in source.get("executed_branches", [])
        if int(arc[0]) <= reference_end_line
    }
    missing_branches = {
        tuple(map(int, arc)) for arc in source.get("missing_branches", [])
        if int(arc[0]) <= reference_end_line
    }
    line_total = len(executed | missing)
    branch_total = len(executed_branches | missing_branches)
    return {
        "line_covered": len(executed),
        "line_total": line_total,
        "line_rate": _rate(len(executed), line_total),
        "branch_covered": len(executed_branches),
        "branch_total": branch_total,
        "branch_rate": _rate(len(executed_branches), branch_total),
        "coverage_semantics": "coverage.py statements and branch arcs",
    }


def _run(
    command: Sequence[str], work: Path, timeout: float, stdin: Optional[str] = None
) -> subprocess.CompletedProcess:
    """Run a tool with captured output and a hard timeout."""
    try:
        completed = subprocess.run(
            list(command), cwd=work, capture_output=True, text=True,
            timeout=timeout, input=stdin,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"command timed out: {list(command)[0]}") from exc
    if completed.returncode != 0:
        output = ((completed.stderr or "") + (completed.stdout or ""))[-4000:]
        raise RuntimeError(f"command failed ({completed.returncode}): {list(command)[:3]}\n{output}")
    return completed


def _tool_version(command: Sequence[str]) -> str:
    try:
        completed = subprocess.run(
            list(command), capture_output=True, text=True, timeout=15, check=False
        )
        return (completed.stdout or completed.stderr).strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return ""


def measure_cpp_task(
    task: Dict, compile_timeout: float, run_timeout: float, compiler: str, gcov: str
) -> Dict[str, object]:
    """Compile, execute, and measure one C++ reference/harness pair."""
    with tempfile.TemporaryDirectory(prefix="semtrans_gcov_") as tmp:
        work = Path(tmp)
        reference = task.get("cpp_prefix", "") + "\n" + task["reference_code"]
        source_name = "candidate.cpp"
        (work / source_name).write_text(
            reference + "\n" + task["cpp_test"], encoding="utf-8"
        )
        command = [
            compiler, "-std=c++17", "-O0", "--coverage", source_name, "-o", "candidate"
        ]
        conda_include = Path(sys.prefix) / "include"
        source_text = (work / source_name).read_text(encoding="utf-8")
        if re.search(r"#\s*include\s*<boost/", source_text) and (conda_include / "boost").is_dir():
            command[1:1] = ["-I", str(conda_include)]
        if re.search(r"#\s*include\s*<openssl/", source_text):
            command.append("-lcrypto")
        _run(command, work, compile_timeout)
        _run([str(work / "candidate")], work, run_timeout)
        _run([gcov, "-b", "-c", "--json-format", source_name], work, compile_timeout)
        result = parse_gcov_report(
            work / "candidate.gcov.json.gz", source_name, len(reference.splitlines())
        )
        result["coverage_semantics"] = "gcov executable lines and taken branches"
        return result


def measure_python_task(
    task: Dict, run_timeout: float, coverage_python: str
) -> Dict[str, object]:
    """Execute and measure one Python reference/harness pair with coverage.py."""
    with tempfile.TemporaryDirectory(prefix="semtrans_coverage_py_") as tmp:
        work = Path(tmp)
        reference = task["reference_code"]
        source_name = "candidate.py"
        (work / source_name).write_text(
            reference + "\n" + task["python_test"], encoding="utf-8"
        )
        completed = _run(
            [coverage_python, "-m", "coverage", "run", "--branch", source_name],
            work,
            run_timeout,
        )
        if "ALL_TESTS_PASSED" not in completed.stdout:
            raise RuntimeError("Python reference harness did not emit ALL_TESTS_PASSED")
        _run(
            [coverage_python, "-m", "coverage", "json", "-o", "coverage.json"],
            work,
            run_timeout,
        )
        return parse_coverage_py_report(
            work / "coverage.json", source_name, len(reference.splitlines())
        )


def measure_python_stdio_task(
    task: Dict, run_timeout: float, coverage_python: str
) -> Dict[str, object]:
    """Measure a complete Python source program against its stdin/stdout case."""
    with tempfile.TemporaryDirectory(prefix="semtrans_coverage_py_stdio_") as tmp:
        work = Path(tmp)
        reference = task["source_code"]
        source_name = "candidate.py"
        (work / source_name).write_text(reference, encoding="utf-8")
        for case in task["stdio_tests"]:
            completed = _run(
                [coverage_python, "-m", "coverage", "run", "--branch", source_name],
                work,
                run_timeout,
                stdin=str(case["stdin"]),
            )
            def normalize(text: str) -> str:
                return "\n".join(
                    line.rstrip() for line in text.replace("\r\n", "\n").splitlines()
                ).rstrip()

            if normalize(completed.stdout) != normalize(str(case["stdout"])):
                raise RuntimeError(f"Python reference output mismatch: {case.get('name', '')}")
        _run(
            [coverage_python, "-m", "coverage", "json", "-o", "coverage.json"],
            work,
            run_timeout,
        )
        result = parse_coverage_py_report(
            work / "coverage.json", source_name, len(reference.splitlines())
        )
        result["coverage_semantics"] = "coverage.py statements and branch arcs for the source program"
        return result


def load_tasks(args: argparse.Namespace) -> List[Dict]:
    """Load one direction/benchmark combination through the production adapters."""
    if args.target_language == "cpp":
        if args.benchmark == "humaneval_x":
            return load_humaneval_x_python_to_cpp(
                args.humaneval_x_cpp_path, args.humaneval_x_python_path, limit=args.limit
            )
        if args.benchmark == "transcoder":
            return load_transcoder_cpp(args.transcoder_path, limit=args.limit)
        return load_codenet_cpp(args.codenet_path, limit=args.limit)
    if args.target_language == "java":
        if args.benchmark != "codenet":
            raise ValueError("Java target coverage is used only for Python-source CodeNet tasks")
        return load_codenet(args.codenet_path, limit=args.limit, language="Python")
    if args.benchmark == "humaneval_x":
        return load_humaneval_x_java_to_python(
            args.humaneval_x_path, args.humaneval_x_python_path, limit=args.limit
        )
    if args.benchmark == "transcoder":
        return load_transcoder_java_to_python(args.transcoder_path, limit=args.limit)
    return load_codenet_java_to_python(args.codenet_path, limit=args.limit)


def _summary(measured: List[Dict]) -> Dict[str, object]:
    """Aggregate per-task macro coverage and pooled counters."""
    result: Dict[str, object] = {"measured": len(measured)}
    for kind in ("line", "branch"):
        rates = [float(row[f"{kind}_rate"]) for row in measured]
        mean, std = mean_std(rates)
        covered = sum(int(row[f"{kind}_covered"]) for row in measured)
        total = sum(int(row[f"{kind}_total"]) for row in measured)
        result[f"{kind}_rate"] = {
            "mean": mean,
            "std": std,
            "min": min(rates) if rates else 0.0,
            "max": max(rates) if rates else 0.0,
            "pooled": _rate(covered, total),
        }
        result[f"{kind}_covered"] = covered
        result[f"{kind}_total"] = total
    return result


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target_language", choices=["java", "cpp", "python"], required=True)
    parser.add_argument("--benchmark", choices=["humaneval_x", "transcoder", "codenet"], required=True)
    parser.add_argument("--humaneval_x_path", default="evaluation_dataset/ZhipuAI/humaneval-x/data/java/data/humaneval.jsonl")
    parser.add_argument("--humaneval_x_cpp_path", default="evaluation_dataset/ZhipuAI/humaneval-x/data/cpp/data/humaneval.jsonl")
    parser.add_argument("--humaneval_x_python_path", default="evaluation_dataset/ZhipuAI/humaneval-x/data/python/data/humaneval.jsonl")
    parser.add_argument("--transcoder_path", default="evaluation_dataset/TransCoder_cleaned")
    parser.add_argument("--codenet_path", default="evaluation_dataset/codenet")
    parser.add_argument("--coverage_python", default=sys.executable)
    parser.add_argument("--compiler", default="g++")
    parser.add_argument("--gcov", default="gcov-12")
    parser.add_argument("--compile_timeout", type=float, default=60)
    parser.add_argument("--run_timeout", type=float, default=20)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--details", required=True)
    args = parser.parse_args(argv)

    tasks = load_tasks(args)
    counts = summarize_counts([int(task["test_count"]) for task in tasks])
    counts["total_tests"] = sum(int(task["test_count"]) for task in tasks)
    measured: List[Dict] = []
    failures: List[Dict] = []
    codenet = args.benchmark == "codenet"
    use_coverage_py = (
        args.target_language == "python" and not codenet
    ) or (codenet and args.target_language != "python")
    use_gcov = args.target_language == "cpp" and not codenet
    use_jacoco = args.target_language == "python" and codenet
    for index, task in enumerate(tasks):
        try:
            if codenet and args.target_language == "python":
                case = task["stdio_tests"][0]
                coverage = measure_stdio_coverage(
                    task["source_code"], str(case["stdin"]), str(case["stdout"]),
                    compile_timeout=args.compile_timeout, run_timeout=args.run_timeout,
                )
            elif codenet:
                coverage = measure_python_stdio_task(task, args.run_timeout, args.coverage_python)
            elif args.target_language == "cpp":
                coverage = measure_cpp_task(
                    task, args.compile_timeout, args.run_timeout, args.compiler, args.gcov
                )
            else:
                coverage = measure_python_task(task, args.run_timeout, args.coverage_python)
            measured.append({"id": task["id"], "test_count": task["test_count"], **coverage})
        except (RuntimeError, ValueError, OSError) as exc:
            failures.append({"id": task["id"], "error": str(exc)[:2000]})
        if index == 0 or (index + 1) % 25 == 0 or index + 1 == len(tasks):
            print(f"coverage {index + 1}/{len(tasks)}; failed={len(failures)}", flush=True)

    scope = (
        "source-language reference program under its supplied stdio test"
        if codenet else
        "target-language reference implementation only; test driver excluded"
    )
    summary = {
        "target_language": args.target_language,
        "benchmark": args.benchmark,
        "task_count": len(tasks),
        "test_counts": counts,
        "coverage_available": True,
        "coverage_scope": scope,
        "zero_denominator_rate": 1.0,
        "aggregation": "macro mean and sample standard deviation; pooled rates also reported",
        "coverage": _summary(measured),
        "failed": len(failures),
        "failures": failures,
        "tools": {
            "compiler": _tool_version([args.compiler, "--version"]) if use_gcov else "",
            "gcov": _tool_version([args.gcov, "--version"]) if use_gcov else "",
            "coverage_python": args.coverage_python if use_coverage_py else "",
            "coverage_python_version": _tool_version([args.coverage_python, "--version"]) if use_coverage_py else "",
            "coverage_py": _tool_version([args.coverage_python, "-m", "coverage", "--version"]) if use_coverage_py else "",
            "javac": _tool_version(["javac", "-version"]) if use_jacoco else "",
            "java": _tool_version(["java", "-version"]) if use_jacoco else "",
            "jacoco": "0.8.12" if use_jacoco else "",
        },
    }
    output = Path(args.output)
    details = Path(args.details)
    output.parent.mkdir(parents=True, exist_ok=True)
    details.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with details.open("w", encoding="utf-8") as handle:
        for row in measured:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"output": str(output), "details": str(details), "measured": len(measured), "failed": len(failures)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
