"""Compile and execute C++ translations against benchmark test harnesses."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

from semtrans.utils.java_runner import (
    COMPILATION_ERROR,
    INVALID_OUTPUT,
    RUNTIME_ERROR,
    SUCCESS,
    TEST_FAILURE,
    TIMEOUT_ERROR,
)

DEFAULT_COMPILE_TIMEOUT = 60
DEFAULT_RUN_TIMEOUT = 20

_CPP_FENCE = re.compile(r"```(?:cpp|c\+\+|cxx|Cpp|C\+\+)?\s*\n(.*?)```", re.DOTALL)


@dataclass
class CppTestResult:
    """Outcome of compiling and running one C++ candidate."""

    success: bool
    error_type: str = SUCCESS
    message: str = ""
    failing_test: Optional[str] = None
    stdout: str = ""
    stderr: str = ""
    compile_output: str = ""
    per_test: Dict[str, bool] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, object]:
        return {
            "success": self.success,
            "error_type": self.error_type,
            "message": self.message,
            "stdout": self.stdout[-2000:],
            "stderr": self.stderr[-2000:],
            "compile_output": self.compile_output[-4000:],
        }

    def short_message(self, limit: int = 1200) -> str:
        """Return a compact description for logs and repair feedback."""
        if self.success:
            return "OK"
        parts = [f"[{self.error_type}]"]
        if self.failing_test:
            parts.append(f"failing test: {self.failing_test}")
        if self.message:
            parts.append(self.message)
        if self.compile_output:
            parts.append(self.compile_output)
        if self.stderr:
            parts.append(self.stderr)
        if self.stdout:
            parts.append(self.stdout)
        return "\n".join(part for part in parts if part)[:limit]


def cpp_available() -> bool:
    """Return whether a C++ compiler is available."""
    return shutil.which("g++") is not None


def cpp_tool_version() -> str:
    """Return the compiler version for run metadata."""
    path = shutil.which("g++")
    if path is None:
        return ""
    try:
        proc = subprocess.run([path, "--version"], capture_output=True, text=True, timeout=15)
        return (proc.stdout or proc.stderr).strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError, IndexError):
        return ""


def extract_cpp_code(text: str) -> str:
    """Extract the final C++ fenced block, falling back to raw source text."""
    if not text:
        return ""
    matches = _CPP_FENCE.findall(text)
    if matches:
        return matches[-1].strip()
    generic = re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.DOTALL)
    for block in reversed(generic):
        if "class " in block or "#include" in block or "int main" in block:
            return block.strip()
    return text.strip()


def _compile_candidate(
    candidate_code: str,
    test_harness: str,
    work: Path,
    compile_timeout: float,
    compiler: Optional[str],
) -> Tuple[Optional[Path], Optional[CppTestResult]]:
    compiler = compiler or shutil.which("g++")
    if compiler is None:
        return None, CppTestResult(False, INVALID_OUTPUT, "g++ is not available")
    candidate = extract_cpp_code(candidate_code)
    if not candidate.strip():
        return None, CppTestResult(False, INVALID_OUTPUT, "empty candidate")

    source_path = work / "candidate.cpp"
    executable = work / "candidate"
    source = candidate + "\n\n" + test_harness + "\n"
    source_path.write_text(source, encoding="utf-8")
    command = [compiler, "-std=c++17", "-O0", "-pipe", str(source_path), "-o", str(executable)]
    conda_include = Path(sys.prefix) / "include"
    if re.search(r"#\s*include\s*<boost/", source) and (conda_include / "boost").is_dir():
        command[1:1] = ["-I", str(conda_include)]
    if re.search(r"#\s*include\s*<openssl/", source):
        command.append("-lcrypto")
    try:
        compiled = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=compile_timeout,
            cwd=work,
        )
    except subprocess.TimeoutExpired:
        return None, CppTestResult(False, TIMEOUT_ERROR, "C++ compilation timed out")
    except OSError as exc:
        return None, CppTestResult(False, COMPILATION_ERROR, str(exc))
    if compiled.returncode != 0:
        output = ((compiled.stderr or "") + (compiled.stdout or ""))[-8000:]
        return None, CppTestResult(
            False, COMPILATION_ERROR, "C++ compilation failed", compile_output=output
        )
    return executable, None


def _execute_candidate(
    executable: Path,
    work: Path,
    run_timeout: float,
    stdin: Optional[str] = None,
    failure_type: str = TEST_FAILURE,
) -> CppTestResult:
    try:
        executed = subprocess.run(
            [str(executable)],
            capture_output=True,
            text=True,
            input=stdin,
            timeout=run_timeout,
            cwd=work,
        )
    except subprocess.TimeoutExpired:
        return CppTestResult(False, TIMEOUT_ERROR, "C++ test execution timed out")
    except OSError as exc:
        return CppTestResult(False, RUNTIME_ERROR, str(exc))
    stdout = executed.stdout or ""
    stderr = executed.stderr or ""
    if executed.returncode != 0:
        return CppTestResult(
            False,
            failure_type,
            f"test process exited with status {executed.returncode}",
            stdout=stdout[-4000:],
            stderr=stderr[-4000:],
        )
    return CppTestResult(True, SUCCESS, "all C++ tests passed", stdout=stdout, stderr=stderr)


def run_cpp_tests(
    candidate_code: str,
    test_harness: str,
    compile_timeout: float = DEFAULT_COMPILE_TIMEOUT,
    run_timeout: float = DEFAULT_RUN_TIMEOUT,
    compiler: Optional[str] = None,
) -> CppTestResult:
    """Compile a candidate with its harness and require the D2 success marker."""
    if not test_harness.strip():
        return CppTestResult(False, INVALID_OUTPUT, "empty test harness")
    with tempfile.TemporaryDirectory(prefix="semtrans_cpp_") as tmp:
        work = Path(tmp)
        executable, error = _compile_candidate(
            candidate_code, test_harness, work, compile_timeout, compiler
        )
        if error:
            return error
        assert executable is not None
        result = _execute_candidate(executable, work, run_timeout)
        if not result.success:
            return result
        if "ALL_TESTS_PASSED" not in result.stdout:
            return CppTestResult(
                False,
                RUNTIME_ERROR,
                "test process did not emit the success marker",
                stdout=result.stdout[-4000:],
                stderr=result.stderr[-4000:],
            )
        return result


def run_cpp_main_test(
    candidate_code: str,
    test_harness: str,
    compile_timeout: float = DEFAULT_COMPILE_TIMEOUT,
    run_timeout: float = DEFAULT_RUN_TIMEOUT,
    compiler: Optional[str] = None,
) -> CppTestResult:
    """Run a complete C++ test driver; assertions or driver checks decide success."""
    if not test_harness.strip():
        return CppTestResult(False, INVALID_OUTPUT, "empty test harness")
    with tempfile.TemporaryDirectory(prefix="semtrans_cpp_main_") as tmp:
        work = Path(tmp)
        executable, error = _compile_candidate(
            candidate_code, test_harness, work, compile_timeout, compiler
        )
        if error:
            return error
        assert executable is not None
        return _execute_candidate(executable, work, run_timeout, failure_type=TEST_FAILURE)


def _normalize_stdout(value: str) -> str:
    return "\n".join(
        line.rstrip() for line in value.replace("\r\n", "\n").splitlines()
    ).rstrip()


def run_cpp_stdio_tests(
    code: str,
    test_cases: Sequence[Dict],
    compile_timeout: float = DEFAULT_COMPILE_TIMEOUT,
    run_timeout: float = DEFAULT_RUN_TIMEOUT,
    compiler: Optional[str] = None,
) -> CppTestResult:
    """Compile one complete C++ program and compare each stdin/stdout case."""
    if not test_cases:
        return CppTestResult(False, INVALID_OUTPUT, "no stdin tests")
    source = extract_cpp_code(code)
    if not re.search(r"\b(?:int|auto)\s+main\s*\(", source):
        return CppTestResult(False, INVALID_OUTPUT, "expected a C++ program with main")

    with tempfile.TemporaryDirectory(prefix="semtrans_cpp_stdio_") as tmp:
        work = Path(tmp)
        executable, error = _compile_candidate(source, "", work, compile_timeout, compiler)
        if error:
            return error
        assert executable is not None
        per_test: Dict[str, bool] = {}
        for index, test in enumerate(test_cases):
            if "stdin" not in test or "stdout" not in test:
                return CppTestResult(False, INVALID_OUTPUT, "stdin/stdout pair required")
            name = str(test.get("name", index))
            result = _execute_candidate(
                executable,
                work,
                run_timeout,
                stdin=str(test["stdin"]),
                failure_type=RUNTIME_ERROR,
            )
            result.failing_test = name
            result.per_test = dict(per_test)
            if not result.success:
                return result
            passed = _normalize_stdout(result.stdout) == _normalize_stdout(str(test["stdout"]))
            per_test[name] = passed
            if not passed:
                return CppTestResult(
                    False,
                    TEST_FAILURE,
                    f"expected stdout: {str(test['stdout'])[:400]!r}",
                    failing_test=name,
                    stdout=result.stdout,
                    stderr=result.stderr,
                    per_test=per_test,
                )
        return CppTestResult(True, SUCCESS, "all C++ stdin/stdout tests passed", per_test=per_test)
