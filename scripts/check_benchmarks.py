#!/usr/bin/env python3
"""Validate local benchmark reference programs without loading a model.

Writes every reference verdict, including failures, so any later dataset
exclusions can be reviewed explicitly. Use --target_language cpp for Python-to-C++
and --target_language python for Java-to-Python tasks. CodeNet submissions across
languages are never assumed to be pairs.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Dict

from semtrans.utils.benchmarks import load_codenet, load_transcoder
from semtrans.utils.cpp_benchmarks import (
    load_codenet_cpp,
    load_humaneval_x_python_to_cpp,
    load_transcoder_cpp,
)
from semtrans.utils.evaluation import (
    verify_cpp_prediction,
    verify_java_prediction,
    verify_python_prediction,
)
from semtrans.utils.python_benchmarks import (
    load_codenet_java_to_python,
    load_humaneval_x_java_to_python,
    load_transcoder_java_to_python,
)
from semtrans.utils.humaneval_x import load_humaneval_x_python_to_java, verify_humaneval_x
from semtrans.utils.java_runner import JavaTestResult


def check_reference(task: Dict, run_timeout: float = 20, compile_timeout: float = 60) -> Dict:
    """Execute one reference using the same Java verifier as evaluation."""
    if "humaneval" in task:
        verdict = verify_humaneval_x(
            task["humaneval"], task["reference_code"], compile_timeout, run_timeout
        )
    elif task.get("reference_language") == "C++":
        verdict = verify_cpp_prediction(
            task["reference_code"], task, compile_timeout=compile_timeout, run_timeout=run_timeout
        )
    elif task.get("target_language") == "python" and task.get("reference_language") == "Python":
        verdict = verify_python_prediction(
            task["reference_code"], task, compile_timeout=compile_timeout, run_timeout=run_timeout
        )
    elif task.get("reference_language") == "Python":
        with tempfile.TemporaryDirectory(prefix="semtrans_ref_python_") as directory:
            path = Path(directory) / "reference.py"
            path.write_text(task["reference_code"], encoding="utf-8")
            verdict = JavaTestResult(success=True)
            for case in task["stdio_tests"]:
                try:
                    completed = subprocess.run(
                        [sys.executable, "-I", str(path)], cwd=directory,
                        input=case["stdin"], capture_output=True, text=True, timeout=run_timeout,
                    )
                    if completed.returncode:
                        verdict = JavaTestResult(success=False, error_type="runtime_error", stderr=completed.stderr)
                    elif _normalize(completed.stdout) != _normalize(case["stdout"]):
                        verdict = JavaTestResult(success=False, error_type="test_failure", stdout=completed.stdout)
                except subprocess.TimeoutExpired:
                    verdict = JavaTestResult(success=False, error_type="timeout")
                if not verdict.success:
                    break
    else:
        verdict = verify_java_prediction(
            task["reference_code"], task, compile_timeout=compile_timeout, run_timeout=run_timeout
        )
    return {
        "id": task["id"],
        "reference_language": task.get("reference_language", "Java"),
        "passed": verdict.success,
        "error_type": verdict.error_type,
        "message": verdict.short_message(1500),
        "test_count": task.get("test_count"),
    }


def _normalize(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").splitlines()).rstrip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=["all", "humaneval_x", "transcoder", "codenet"], default="all")
    parser.add_argument("--target_language", choices=["java", "cpp", "python"], default="java")
    parser.add_argument("--root", default="evaluation_dataset")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--run_timeout", type=float, default=20)
    parser.add_argument("--compile_timeout", type=float, default=60)
    parser.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    root = Path(args.root)
    tasks = []
    groups = ["humaneval_x", "transcoder", "codenet"] if args.benchmark == "all" else [args.benchmark]
    for name in groups:
        if name == "humaneval_x":
            split_root = root / "ZhipuAI/humaneval-x/data"
            if args.target_language == "python":
                tasks.extend(load_humaneval_x_java_to_python(
                    str(split_root / "java/data/humaneval.jsonl"),
                    str(split_root / "python/data/humaneval.jsonl"), limit=args.limit,
                ))
            elif args.target_language == "cpp":
                tasks.extend(load_humaneval_x_python_to_cpp(
                    str(split_root / "cpp/data/humaneval.jsonl"),
                    str(split_root / "python/data/humaneval.jsonl"), limit=args.limit,
                ))
            else:
                loaded = load_humaneval_x_python_to_java(
                    str(split_root / "java/data/humaneval.jsonl"),
                    str(split_root / "python/data/humaneval.jsonl"), limit=args.limit,
                )
                tasks.extend({
                    "id": item.task_id, "humaneval": item,
                    "reference_code": item.reference_solution(),
                } for item in loaded)
        elif name == "transcoder":
            if args.target_language == "python":
                loader = load_transcoder_java_to_python
            else:
                loader = load_transcoder_cpp if args.target_language == "cpp" else load_transcoder
            tasks.extend(loader(str(root / "TransCoder_cleaned"), limit=args.limit))
        else:
            if args.target_language == "python":
                tasks.extend(load_codenet_java_to_python(str(root / "codenet"), limit=args.limit))
            elif args.target_language == "cpp":
                tasks.extend(load_codenet_cpp(str(root / "codenet"), limit=args.limit))
            else:
                tasks.extend(load_codenet(str(root / "codenet"), limit=args.limit))
                tasks.extend(load_codenet(str(root / "codenet"), limit=args.limit, language="Java"))
    print(f"Checking {len(tasks)} references with {args.workers} workers", flush=True)
    results = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        for row in executor.map(
            lambda task: check_reference(task, args.run_timeout, args.compile_timeout), tasks
        ):
            results.append(row)
            if not row["passed"]:
                print(f"FAIL {row['id']}: {row['error_type']}", flush=True)
            if len(results) % 50 == 0:
                print(f"Checked {len(results)}/{len(tasks)}", flush=True)
    fingerprint = hashlib.sha256(json.dumps([
        {key: task.get(key) for key in (
            "id", "source_code", "reference_code", "java_test", "cpp_prefix", "cpp_test",
            "python_test", "stdio_tests", "target_interface"
        )}
        for task in tasks
    ], sort_keys=True).encode("utf-8")).hexdigest()
    default_output = "outputs/benchmark_reference_checks.json"
    if args.target_language == "cpp":
        default_output = "outputs/benchmark_reference_checks_cpp.json"
    elif args.target_language == "python":
        default_output = "outputs/benchmark_reference_checks_python.json"
    output = Path(args.output or default_output)
    output.parent.mkdir(parents=True, exist_ok=True)
    passed = sum(row["passed"] for row in results)
    output.write_text(json.dumps({
        "total": len(results), "passed": passed, "failed": len(results) - passed,
        "target_language": args.target_language,
        "content_sha256": fingerprint, "results": results,
        "run_timeout": args.run_timeout, "compile_timeout": args.compile_timeout,
    }, indent=2), encoding="utf-8")
    print(f"{passed}/{len(results)} references pass; report: {output}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
