"""
Evaluation utilities for Python -> Java/C++ and Java -> Python translation.

All metrics are produced from real compilation and execution of the generated
programs; a prediction only counts as correct when every test case passes.
"""

from __future__ import annotations

import math
import logging
import re
from typing import Dict, List, Optional, Sequence, Tuple

from semtrans.utils.java_runner import (
    COMPILATION_ERROR,
    ERROR_TYPES,
    INVALID_OUTPUT,
    JavaTestResult,
    run_java_main_test,
    run_java_tests,
    run_java_stdio_tests,
)
from semtrans.utils.cpp_runner import (
    CppTestResult,
    run_cpp_main_test,
    run_cpp_stdio_tests,
)
from semtrans.utils.python_runner import (
    PythonTestResult,
    run_python_stdio_tests,
    run_python_tests,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def compute_pass_at_k(
    num_samples: int,
    num_correct: int,
    k: int = 1,
) -> float:
    """
    Compute the unbiased pass@k estimator of Chen et al. (2021).

    For ``k = 1`` this reduces to ``num_correct / num_samples``.

    Args:
        num_samples: Number of tasks (``n``).
        num_correct: Number of tasks solved (``c``).
        k: Number of samples drawn per task.

    Returns:
        The estimated pass@k, or 0.0 when there are fewer samples than ``k``.

    Raises:
        ValueError: If ``k`` is not positive or the counts are inconsistent.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    if num_correct < 0 or num_samples < 0 or num_correct > num_samples:
        raise ValueError("require 0 <= num_correct <= num_samples")
    if num_samples - num_correct < k:
        return 1.0
    if num_correct == 0:
        return 0.0
    if num_samples == 0:
        return 0.0
    return 1.0 - math.comb(num_samples - num_correct, k) / math.comb(num_samples, k)


def pass_at_1(results: Sequence[bool]) -> float:
    """
    Fraction of tasks solved by a single greedy prediction.

    Args:
        results: One boolean per task (True = passed all tests).

    Returns:
        Pass@1 in ``[0, 1]``; 0.0 for an empty list.
    """
    if not results:
        return 0.0
    return sum(1 for value in results if value) / len(results)


def verify_java_prediction(
    code: str,
    task: Dict,
    compile_timeout: float = 60,
    run_timeout: float = 20,
) -> JavaTestResult:
    """
    Verify one prediction against a task.

    Supports both harness flavours:

    * ``task["variants"]`` / ``task["test_cases"]`` -- structural test cases
      (D2-style tasks).  Each argument style is tried until one compiles.
    * ``task["java_test"]`` -- a complete ``Main`` class (HumanEval-X style).

    Args:
        code: Candidate Java source.
        task: Task dictionary.
        compile_timeout: ``javac`` timeout.
        run_timeout: ``java`` timeout.

    Returns:
        The :class:`JavaTestResult` of the first successful variant, or of the
        last attempt when all variants fail.
    """
    if "stdio_tests" in task:
        return run_java_stdio_tests(
            code, task["stdio_tests"], compile_timeout=compile_timeout, run_timeout=run_timeout
        )
    java_test = task.get("java_test")
    if java_test:
        return run_java_main_test(
            code,
            java_test,
            compile_timeout=compile_timeout,
            run_timeout=run_timeout,
        )

    variants = task.get("variants") or [task.get("test_cases") or []]
    last_result: Optional[JavaTestResult] = None
    for variant in variants:
        result = run_java_tests(
            code,
            variant,
            compile_timeout=compile_timeout,
            run_timeout=run_timeout,
        )
        if result.success:
            return result
        last_result = result
        # A genuine test failure or a timeout is signature-independent: only
        # keep trying other styles when the candidate did not compile.
        if result.error_type not in (COMPILATION_ERROR, INVALID_OUTPUT):
            return result
    if last_result is None:
        return JavaTestResult(
            success=False, error_type=INVALID_OUTPUT, message="task has no test cases"
        )
    return last_result


def verify_cpp_prediction(
    code: str,
    task: Dict,
    compile_timeout: float = 60,
    run_timeout: float = 20,
) -> CppTestResult:
    """Verify a C++ prediction against a stdio or complete-driver task."""
    if "stdio_tests" in task:
        return run_cpp_stdio_tests(
            code, task["stdio_tests"], compile_timeout=compile_timeout, run_timeout=run_timeout
        )
    cpp_test = task.get("cpp_test")
    if not cpp_test:
        return CppTestResult(False, INVALID_OUTPUT, "task has no C++ test harness")

    from semtrans.utils.cpp_runner import extract_cpp_code

    generated = extract_cpp_code(code)
    attempts = [generated]
    declaration = task.get("cpp_declaration", "")
    if declaration:
        method_match = re.search(r"(\w+)\s*\([^;{}]*\)\s*\{?\s*$", declaration.strip())
        method_name = method_match.group(1) if method_match else ""
        if method_name and not re.search(rf"\b{re.escape(method_name)}\s*\(", generated):
            attempts.append(declaration + "\n" + generated + "\n}")

    last_result: Optional[CppTestResult] = None
    for attempt in attempts:
        candidate = task.get("cpp_prefix", "") + "\n" + attempt
        result = run_cpp_main_test(
            candidate, cpp_test, compile_timeout=compile_timeout, run_timeout=run_timeout
        )
        if result.success:
            return result
        last_result = result
        if result.error_type != COMPILATION_ERROR:
            return result
    return last_result or CppTestResult(False, INVALID_OUTPUT, "model produced no C++ code")


def verify_python_prediction(
    code: str,
    task: Dict,
    compile_timeout: float = 60,
    run_timeout: float = 20,
) -> PythonTestResult:
    """Verify a Python function or complete program using real execution."""
    del compile_timeout
    if "stdio_tests" in task:
        return run_python_stdio_tests(code, task["stdio_tests"], run_timeout=run_timeout)
    python_test = task.get("python_test")
    if not python_test:
        return PythonTestResult(False, INVALID_OUTPUT, "task has no Python test harness")
    return run_python_tests(code, python_test, run_timeout=run_timeout)


def evaluate_translation(
    predictions: Sequence[str],
    tasks: Sequence[Dict],
    language: str = "java",
    compile_timeout: float = 60,
    run_timeout: float = 20,
) -> Dict:
    """
    Evaluate predictions against tasks with real compilation and unit tests.

    Args:
        predictions: Generated code, aligned with ``tasks``.
        tasks: Task dictionaries (see :func:`verify_java_prediction`).
        language: Target language, ``java``, ``cpp`` or ``python``.
        compile_timeout: Compiler timeout.
        run_timeout: Per-test execution timeout.

    Returns:
        Dictionary with ``pass@1``, ``ca@1``, counts, per-task records and the
        distribution of error types.

    Raises:
        ValueError: If the argument lengths differ or the language is unsupported.
    """
    language = language.lower()
    if language not in ("java", "cpp", "python"):
        raise ValueError(f"unsupported language: {language}")
    if len(predictions) != len(tasks):
        raise ValueError(
            f"predictions ({len(predictions)}) and tasks ({len(tasks)}) differ in length"
        )

    outcomes: List[bool] = []
    error_distribution: Dict[str, int] = {name: 0 for name in ERROR_TYPES}
    per_task: List[Dict] = []

    verifier = {
        "java": verify_java_prediction,
        "cpp": verify_cpp_prediction,
        "python": verify_python_prediction,
    }[language]
    for index, (prediction, task) in enumerate(zip(predictions, tasks)):
        result = verifier(
            prediction, task, compile_timeout=compile_timeout, run_timeout=run_timeout
        )
        outcomes.append(result.success)
        error_distribution[result.error_type] = (
            error_distribution.get(result.error_type, 0) + 1
        )
        per_task.append(
            {
                "index": index,
                "id": task.get("id", ""),
                "passed": bool(result.success),
                "error_type": result.error_type,
                "message": result.short_message(600),
            }
        )

    passed = sum(1 for value in outcomes if value)
    metrics = {
        "pass@1": pass_at_1(outcomes),
        "ca@1": pass_at_1(outcomes),
        "total": len(outcomes),
        "passed": passed,
        "failed": len(outcomes) - passed,
        "error_distribution": error_distribution,
        "per_task": per_task,
    }
    logger.info(
        "Evaluation: %d/%d tasks passed (CA@1 = %.4f)",
        passed,
        len(outcomes),
        metrics["ca@1"],
    )
    return metrics


def run_tests(
    code: str,
    test_cases: Sequence[Dict],
    language: str = "java",
    compile_timeout: float = 60,
    run_timeout: float = 20,
) -> Tuple[bool, str]:
    """
    Compile and test a single candidate.

    Args:
        code: Candidate source.
        test_cases: Structural test cases.
        language: Target language (``java`` only).
        compile_timeout: ``javac`` timeout.
        run_timeout: ``java`` timeout.

    Returns:
        Tuple ``(success, error_type)``.

    Raises:
        ValueError: For unsupported languages.
    """
    if language.lower() != "java":
        raise ValueError(f"unsupported language: {language}")
    result = run_java_tests(
        code,
        list(test_cases),
        compile_timeout=compile_timeout,
        run_timeout=run_timeout,
    )
    return result.success, result.error_type


def run_java_tests_compat(
    code: str, test_cases: Sequence[Dict]
) -> Tuple[bool, str]:
    """
    Backwards-compatible wrapper around :func:`run_tests` for Java.

    Args:
        code: Candidate source.
        test_cases: Structural test cases.

    Returns:
        Tuple ``(success, error_type)``.
    """
    return run_tests(code, test_cases, language="java")


def calculate_metrics(results: Sequence[Dict]) -> Dict:
    """
    Aggregate a list of per-task result records.

    Args:
        results: Records containing ``passed`` (and optionally ``file_name``).

    Returns:
        Dictionary of aggregate metrics.
    """
    total = len(results)
    passed = sum(1 for record in results if record.get("passed", False))
    return {
        "total_samples": total,
        "passed": passed,
        "failed": total - passed,
        "accuracy": passed / total if total else 0.0,
        "pass_rate": passed / total if total else 0.0,
    }


def print_evaluation_report(metrics: Dict) -> None:
    """
    Print a human-readable evaluation report.

    Args:
        metrics: Output of :func:`evaluate_translation` or
            :func:`calculate_metrics`.
    """
    total = metrics.get("total", metrics.get("total_samples", 0))
    passed = metrics.get("passed", 0)
    ca1 = metrics.get("ca@1", metrics.get("accuracy", 0.0))
    print("\n" + "=" * 60)
    print("EVALUATION REPORT")
    print("=" * 60)
    print(f"Total tasks:   {total}")
    print(f"Passed:        {passed}")
    print(f"Failed:        {total - passed}")
    print(f"CA@1:          {ca1 * 100:.2f}%")
    distribution = metrics.get("error_distribution")
    if distribution:
        print("-" * 60)
        for name, count in distribution.items():
            if count:
                print(f"  {name:<20} {count}")
    print("=" * 60 + "\n")
