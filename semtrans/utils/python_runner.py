"""Execute Python translations against standalone test harnesses."""

from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict

from semtrans.utils.java_runner import (
    COMPILATION_ERROR,
    INVALID_OUTPUT,
    RUNTIME_ERROR,
    SUCCESS,
    TEST_FAILURE,
    TIMEOUT_ERROR,
)

DEFAULT_RUN_TIMEOUT = 20
_PYTHON_FENCE = re.compile(r"```(?:python|py|Python)?\s*\n(.*?)```", re.DOTALL)


@dataclass
class PythonTestResult:
    """Outcome of executing a Python candidate and its tests."""

    success: bool
    error_type: str = SUCCESS
    message: str = ""
    stdout: str = ""
    stderr: str = ""

    def as_dict(self) -> Dict[str, object]:
        return {
            "success": self.success,
            "error_type": self.error_type,
            "message": self.message,
            "stdout": self.stdout[-2000:],
            "stderr": self.stderr[-4000:],
        }

    def short_message(self, limit: int = 1200) -> str:
        """Return a compact description of the verification outcome."""
        if self.success:
            return "OK"
        text = "\n".join(
            part for part in (f"[{self.error_type}]", self.message, self.stderr, self.stdout) if part
        )
        return text[:limit]


def extract_python_code(text: str) -> str:
    """Extract the final Python fenced block, falling back to raw source text."""
    if not text:
        return ""
    matches = _PYTHON_FENCE.findall(text)
    if matches:
        return matches[-1].strip()
    generic = re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.DOTALL)
    if generic:
        return generic[-1].strip()
    return text.strip()


def run_python_tests(
    candidate_code: str,
    test_harness: str,
    run_timeout: float = DEFAULT_RUN_TIMEOUT,
) -> PythonTestResult:
    """Execute a candidate with its harness in a temporary directory."""
    candidate = extract_python_code(candidate_code)
    if not candidate.strip() or not test_harness.strip():
        return PythonTestResult(False, INVALID_OUTPUT, "empty candidate or test harness")
    with tempfile.TemporaryDirectory(prefix="semtrans_python_") as tmp:
        source = Path(tmp) / "candidate.py"
        source.write_text(candidate + "\n\n" + test_harness + "\n", encoding="utf-8")
        try:
            executed = subprocess.run(
                [sys.executable, str(source)],
                capture_output=True,
                text=True,
                timeout=run_timeout,
                cwd=tmp,
            )
        except subprocess.TimeoutExpired:
            return PythonTestResult(False, TIMEOUT_ERROR, "Python test execution timed out")
        stdout = executed.stdout or ""
        stderr = executed.stderr or ""
        if executed.returncode != 0:
            error_type = RUNTIME_ERROR
            if "AssertionError" in stderr:
                error_type = TEST_FAILURE
            elif "SyntaxError" in stderr or "IndentationError" in stderr:
                error_type = COMPILATION_ERROR
            return PythonTestResult(
                False,
                error_type,
                f"Python test process exited with status {executed.returncode}",
                stdout=stdout[-4000:],
                stderr=stderr[-4000:],
            )
        if "ALL_TESTS_PASSED" not in stdout:
            return PythonTestResult(
                False,
                RUNTIME_ERROR,
                "Python test process did not emit the success marker",
                stdout=stdout[-4000:],
                stderr=stderr[-4000:],
            )
        return PythonTestResult(True, SUCCESS, "all Python tests passed", stdout=stdout, stderr=stderr)


def _normalize_stdio(text: str) -> str:
    return "\n".join(
        line.rstrip() for line in text.replace("\r\n", "\n").splitlines()
    ).rstrip()


def run_python_stdio_tests(
    candidate_code: str,
    test_cases,
    run_timeout: float = DEFAULT_RUN_TIMEOUT,
) -> PythonTestResult:
    """Execute a complete Python program against supplied stdin/stdout pairs."""
    candidate = extract_python_code(candidate_code)
    if not candidate.strip() or not test_cases:
        return PythonTestResult(False, INVALID_OUTPUT, "empty candidate or no test cases")
    with tempfile.TemporaryDirectory(prefix="semtrans_python_stdio_") as tmp:
        source = Path(tmp) / "candidate.py"
        source.write_text(candidate + "\n", encoding="utf-8")
        for case in test_cases:
            name = str(case.get("name", "test"))
            try:
                executed = subprocess.run(
                    [sys.executable, "-I", str(source)],
                    input=str(case.get("stdin", "")),
                    capture_output=True,
                    text=True,
                    timeout=run_timeout,
                    cwd=tmp,
                )
            except subprocess.TimeoutExpired:
                return PythonTestResult(False, TIMEOUT_ERROR, f"Python test timed out: {name}")
            stdout = executed.stdout or ""
            stderr = executed.stderr or ""
            if executed.returncode != 0:
                error_type = RUNTIME_ERROR
                if "SyntaxError" in stderr or "IndentationError" in stderr:
                    error_type = COMPILATION_ERROR
                return PythonTestResult(
                    False,
                    error_type,
                    f"Python test process exited with status {executed.returncode}: {name}",
                    stdout=stdout[-4000:],
                    stderr=stderr[-4000:],
                )
            expected = str(case.get("stdout", ""))
            if _normalize_stdio(stdout) != _normalize_stdio(expected):
                return PythonTestResult(
                    False,
                    TEST_FAILURE,
                    f"stdout mismatch: {name}",
                    stdout=stdout[-4000:],
                    stderr=stderr[-4000:],
                )
        return PythonTestResult(True, SUCCESS, "all stdin/stdout tests passed")
