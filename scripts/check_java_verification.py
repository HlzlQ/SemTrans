#!/usr/bin/env python3
"""
Self-check for the Java verification chain.

Proves that verification is real and two-sided: a correct translation passes, and
each distinct failure mode (wrong logic, compile error, runtime exception,
timeout, missing tests) is reported with its own error category.  D2 tasks and
HumanEval-X tasks are both exercised, including a canonical-solution sanity check
that would fail if the harness were broken.

Usage::

    export PYTHONPATH="$PWD"
    python scripts/check_java_verification.py
    python scripts/check_java_verification.py --d2 data/D2.jsonl \
        --humaneval_x evaluation_dataset/ZhipuAI/humaneval-x/data/java/data/humaneval.jsonl

Exit code 0 means every check passed.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Dict, List

from semtrans.utils.config import resolve_data_path
from semtrans.utils.evaluation import verify_java_prediction
from semtrans.utils.humaneval_x import (
    load_humaneval_x_java,
    reference_sanity_check,
    verify_humaneval_x,
)
from semtrans.utils.java_runner import (
    run_java_main_test,
    COMPILATION_ERROR,
    RUNTIME_ERROR,
    SUCCESS,
    TEST_FAILURE,
    TIMEOUT_ERROR,
    java_available,
    run_java_tests,
)
from semtrans.utils.task_pool import build_task_pool, load_d2_records

ADD_CASES = [
    {"name": "t0", "call": "s.add(1, 2)", "expected": "3"},
    {"name": "t1", "call": "s.add(-5, 5)", "expected": "0"},
]

GOOD_JAVA = """
class Solution {
    public int add(int a, int b) { return a + b; }
}
"""

WRONG_JAVA = """
class Solution {
    public int add(int a, int b) { return a - b; }
}
"""

BROKEN_JAVA = "class Solution { public int add(int a, int b) { return a + } }"

CRASHING_JAVA = """
class Solution {
    public int add(int a, int b) { return 1 / (a - 1); }
}
"""

LOOPING_JAVA = """
class Solution {
    public int add(int a, int b) { while (true) { } }
}
"""


class Checks:
    """Collects pass/fail results and prints a report."""

    def __init__(self) -> None:
        self.results: List[Dict] = []

    def check(self, name: str, condition: bool, detail: str = "") -> bool:
        """Record a single check."""
        self.results.append({"name": name, "passed": bool(condition), "detail": detail})
        print(f"[{'PASS' if condition else 'FAIL'}] {name}" + (f" :: {detail}" if detail else ""))
        return bool(condition)

    def report(self) -> int:
        """Print a summary and return the process exit code."""
        failed = [r for r in self.results if not r["passed"]]
        print("\n" + "=" * 70)
        print(f"{len(self.results) - len(failed)}/{len(self.results)} checks passed")
        for item in failed:
            print(f"  FAILED: {item['name']} :: {item['detail']}")
        print("=" * 70)
        return 0 if not failed else 1


def check_core_categories(checks: Checks) -> None:
    """Verify each error category on a trivially checkable program."""
    result = run_java_tests(GOOD_JAVA, ADD_CASES)
    checks.check(
        "correct translation passes",
        result.success and result.error_type == SUCCESS,
        result.error_type,
    )

    result = run_java_tests(WRONG_JAVA, ADD_CASES)
    checks.check(
        "wrong translation is a test_failure",
        (not result.success) and result.error_type == TEST_FAILURE,
        f"{result.error_type} (failing test: {result.failing_test})",
    )

    result = run_java_tests(BROKEN_JAVA, ADD_CASES)
    checks.check(
        "syntax error is a compilation_error",
        (not result.success) and result.error_type == COMPILATION_ERROR,
        result.error_type,
    )

    result = run_java_tests(CRASHING_JAVA, ADD_CASES)
    checks.check(
        "uncaught exception is a runtime_error",
        (not result.success) and result.error_type == RUNTIME_ERROR,
        result.error_type,
    )

    result = run_java_tests(LOOPING_JAVA, ADD_CASES, run_timeout=3)
    checks.check(
        "infinite loop hits the timeout",
        (not result.success) and result.error_type == TIMEOUT_ERROR,
        result.error_type,
    )

    result = run_java_tests(GOOD_JAVA, [])
    checks.check(
        "a candidate with no tests is never reported as a pass",
        not result.success,
        result.error_type,
    )


def check_d2_tasks(checks: Checks, d2_path: str) -> None:
    """Verify the harness on real D2 tasks: wrong code fails, right code passes."""
    records = load_d2_records(d2_path, limit=40)
    tasks, stats = build_task_pool(records, limit=10)
    checks.check("D2 tasks built with Java harnesses", len(tasks) > 0, json.dumps(stats.as_dict()))
    if not tasks:
        return

    wrong = "class Solution { public Object nothing(Object... a) { return null; } }"
    spurious = sum(1 for task in tasks if verify_java_prediction(wrong, task).success)
    checks.check(
        "a stub class passes none of the D2 tasks",
        spurious == 0,
        f"{spurious}/{len(tasks)} spuriously passed",
    )

    # Two hand-written correct translations for the first tasks in the pool.
    known_correct = {
        "filter_strings_by_prefix": """
class Solution {
    public java.util.List<String> filter_strings_by_prefix(java.util.List<String> l, String p) {
        java.util.List<String> out = new java.util.ArrayList<>();
        for (String s : l) if (s.startsWith(p)) out.add(s);
        return out;
    }
}
""",
        "parse_verbosity": """
class Solution {
    public int parse_verbosity(String a) {
        switch (a) {
            case "quiet": return 0;
            case "normal": return 1;
            case "verbose": return 2;
            case "debug": return 3;
            default: return 0;
        }
    }
}
""",
    }
    checked = 0
    for task in tasks:
        name = next(
            (key for key in known_correct if f"def {key}(" in task["source_code"]), None
        )
        if not name:
            continue
        result = verify_java_prediction(known_correct[name], task)
        checked += 1
        checks.check(
            f"hand-written correct Java passes D2 task {task['id']}",
            result.success,
            result.short_message(200).replace("\n", " | "),
        )
    checks.check(
        "at least one D2 task exercised with a known-correct translation",
        checked > 0,
        f"{checked} task(s)",
    )

    # Mutating a correct translation must break verification.
    if checked:
        task = next(
            t for t in tasks
            if any(f"def {k}(" in t["source_code"] for k in known_correct)
        )
        name = next(k for k in known_correct if f"def {k}(" in task["source_code"])
        mutated = known_correct[name].replace("startsWith", "endsWith").replace(
            'case "debug": return 3;', 'case "debug": return 9;'
        )
        checks.check(
            "mutating the correct translation is detected",
            not verify_java_prediction(mutated, task).success,
            task["id"],
        )


def check_humaneval_x(checks: Checks, humaneval_path: str) -> None:
    """Verify the HumanEval-X harness against canonical solutions."""
    tasks = load_humaneval_x_java(humaneval_path, limit=20)
    checks.check("HumanEval-X tasks loaded", len(tasks) > 0, f"{len(tasks)} tasks")
    if not tasks:
        return

    sanity = reference_sanity_check(tasks)
    checks.check(
        "canonical HumanEval-X solutions pass the harness",
        sanity["passed"] == sanity["total"],
        f"{sanity['passed']}/{sanity['total']} passed; failing: {sanity['failing'][:3]}",
    )

    task = tasks[0]
    checks.check(
        "a stub solution fails the HumanEval-X harness",
        not verify_humaneval_x(task, "class Solution {}").success,
        task.task_id,
    )

    # Mutation test: the canonical solutions pass, so small semantic edits to
    # them must be rejected.  This is what rules out a harness that only checks
    # that the code compiles.
    mutants_checked, mutants_caught, survivors = 0, 0, []
    for candidate in tasks:
        reference = candidate.reference_solution()
        for original, replacement in (
            ("return true;", "return false;"),
            ("return false;", "return true;"),
            ("return true", "return false"),
            (" + ", " - "),
            (" < ", " <= "),
            ("int i = 0", "int i = 1"),
        ):
            if original not in reference:
                continue
            mutant = reference.replace(original, replacement, 1)
            mutants_checked += 1
            if run_java_main_test(mutant, candidate.java_test).success:
                survivors.append(f"{candidate.task_id}: {original!r}->{replacement!r}")
            else:
                mutants_caught += 1
            break  # one mutant per task keeps this fast
    checks.check(
        "semantic mutants of canonical solutions are rejected",
        mutants_checked > 0 and not survivors,
        f"{mutants_caught}/{mutants_checked} caught"
        + (f"; survivors: {survivors[:3]}" if survivors else ""),
    )


def main(argv=None) -> int:
    """Run every Java-verification check."""
    parser = argparse.ArgumentParser(description="Check SemTrans Java verification")
    parser.add_argument("--d2", default="data/D2.jsonl")
    parser.add_argument(
        "--humaneval_x",
        default="evaluation_dataset/ZhipuAI/humaneval-x/data/java/data/humaneval.jsonl",
    )
    args = parser.parse_args(argv)

    checks = Checks()
    if not java_available():
        checks.check("javac and java available", False, "not found on PATH")
        return checks.report()
    checks.check("javac and java available", True)

    print("\n" + "=" * 70)
    print("ERROR CATEGORIES")
    print("=" * 70)
    check_core_categories(checks)

    print("\n" + "=" * 70)
    print("D2 TASK HARNESSES")
    print("=" * 70)
    d2_path = resolve_data_path(args.d2, kind="d2")
    if d2_path:
        check_d2_tasks(checks, d2_path)
    else:
        checks.check("D2 dataset located", False, args.d2)

    print("\n" + "=" * 70)
    print("HUMANEVAL-X HARNESS")
    print("=" * 70)
    humaneval_path = resolve_data_path(args.humaneval_x, kind="humaneval_x")
    if humaneval_path:
        check_humaneval_x(checks, humaneval_path)
    else:
        checks.check("HumanEval-X dataset located", False, args.humaneval_x)

    return checks.report()


if __name__ == "__main__":
    sys.exit(main())
