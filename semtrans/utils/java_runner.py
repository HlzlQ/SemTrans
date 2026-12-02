"""
Real Java compilation and unit-test execution.

This module provides the verification back-end used by Stage III and by the
evaluation scripts.  It performs *actual* ``javac`` compilation and ``java``
execution of generated programs, and classifies every failure into one of
``compilation_error`` / ``test_failure`` / ``runtime_error`` / ``timeout``.

Two test-case flavours are supported:

1. **Return-value test cases** (used by the D2-style translation tasks)::

       {"call": "s.add(1, 2)", "expected": "3", "type": "int"}

   ``call`` is a Java expression evaluated against a ``Solution`` instance
   named ``s`` and ``expected`` is a Java expression for the expected value.
   ``type`` is an optional hint (``int``, ``double``, ``double[]``,
   ``List<Integer>`` ...); comparison falls back to a structural,
   tolerance-aware equality either way.

2. **Whole-program test harnesses** (used by HumanEval-X, whose ``test`` field
   is already a ``Main`` class that throws ``AssertionError``)::

       run_java_main_test(solution_source, main_source)

All execution happens in a throw-away temporary directory with a hard timeout,
because the generated Java code must be treated as untrusted.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

DEFAULT_COMPILE_TIMEOUT = 60
DEFAULT_RUN_TIMEOUT = 20

SUCCESS = "success"
COMPILATION_ERROR = "compilation_error"
TEST_FAILURE = "test_failure"
RUNTIME_ERROR = "runtime_error"
TIMEOUT_ERROR = "timeout"
INVALID_OUTPUT = "invalid_output"

ERROR_TYPES: Tuple[str, ...] = (
    SUCCESS,
    COMPILATION_ERROR,
    TEST_FAILURE,
    RUNTIME_ERROR,
    TIMEOUT_ERROR,
    INVALID_OUTPUT,
)

_JAVA_FENCE = re.compile(r"```(?:java|Java)?\s*\n(.*?)```", re.DOTALL)
_CLASS_DECL = re.compile(r"\b(?:public\s+|final\s+|abstract\s+)*class\s+(\w+)")
_PACKAGE_DECL = re.compile(r"^\s*package\s+[\w.]+\s*;", re.MULTILINE)


@dataclass
class JavaTestResult:
    """Outcome of compiling and executing one candidate solution."""

    success: bool
    error_type: str = SUCCESS
    message: str = ""
    failing_test: Optional[str] = None
    stdout: str = ""
    stderr: str = ""
    compile_output: str = ""
    per_test: Dict[str, bool] = field(default_factory=dict)

    def short_message(self, limit: int = 1200) -> str:
        """Return a compact, prompt-friendly description of the failure."""
        if self.success:
            return "OK"
        parts = [f"[{self.error_type}]"]
        if self.failing_test:
            parts.append(f"failing test: {self.failing_test}")
        if self.compile_output:
            parts.append(self.compile_output)
        if self.stderr:
            parts.append(self.stderr)
        if self.stdout:
            parts.append(self.stdout)
        text = "\n".join(p for p in parts if p)
        return text[:limit]


# ---------------------------------------------------------------------------
# Tool availability and source normalisation
# ---------------------------------------------------------------------------

def java_available() -> bool:
    """Return True when both ``javac`` and ``java`` are on the PATH."""
    return shutil.which("javac") is not None and shutil.which("java") is not None


def java_tool_versions() -> Dict[str, str]:
    """
    Return the ``javac``/``java`` version strings for run metadata.

    Missing tools map to an empty string; the first line of each tool's
    version output is kept.
    """
    versions: Dict[str, str] = {}
    for tool in ("javac", "java"):
        versions[tool] = ""
        path = shutil.which(tool)
        if path is None:
            continue
        try:
            proc = subprocess.run(
                [path, "-version"], capture_output=True, text=True, timeout=15
            )
            output = (proc.stdout or "") + (proc.stderr or "")
            versions[tool] = output.strip().splitlines()[0] if output.strip() else ""
        except (OSError, subprocess.SubprocessError):
            continue
    return versions


def extract_java_code(text: str) -> str:
    """
    Extract Java source from a model response.

    Prefers a fenced ```java block, then any fenced block that looks like Java,
    and finally falls back to the raw text.
    """
    if not text:
        return ""
    matches = _JAVA_FENCE.findall(text)
    if matches:
        # The last fenced block is the final answer when a model emits several.
        return matches[-1].strip()
    generic = re.findall(r"```\s*\n(.*?)```", text, flags=re.DOTALL)
    for block in reversed(generic):
        if "class " in block or "public " in block:
            return block.strip()
    return _trim_to_java_start(text.strip())


_JAVA_START = re.compile(
    r"(?:^|(?<=\s))(?:(?:import\s+(?:static\s+)?|package\s+)[\w.*]+\s*;|(?:public\s+|final\s+|"
    r"abstract\s+)*(?:class|interface|enum)\s+\w+)",
    re.MULTILINE,
)


def _trim_to_java_start(text: str) -> str:
    """
    Drop prose that precedes the first Java declaration.

    Models sometimes answer without a fenced block, e.g. ``"Step 3: Code\nclass
    Solution {...}"``.  Cutting at the first ``import``/``class`` declaration
    yields a compilable unit instead of one polluted by the header line.

    Args:
        text: Raw candidate text.

    Returns:
        The text starting at the first Java declaration, or ``text`` unchanged
        when no declaration is found.
    """
    match = _JAVA_START.search(text)
    if match:
        return text[match.start():].strip()
    return text


def prepare_solution_source(code: str) -> Tuple[str, str]:
    """
    Turn a model response into a compilable Java compilation unit.

    Args:
        code: Raw model output or already-extracted Java code.

    Returns:
        Tuple of (public class name, Java source).  When the candidate does not
        declare any class, the code is wrapped in ``class Solution { ... }``
        on the assumption that it is a bare method body.
    """
    source = extract_java_code(code)
    source = _PACKAGE_DECL.sub("", source).strip()

    if source.count("{") != source.count("}"):
        # Attempt a cheap repair: append the missing closing braces, which is
        # what truncated generations usually need.
        missing = source.count("{") - source.count("}")
        if missing > 0:
            source = source + "\n" + "}" * missing

    classes = _CLASS_DECL.findall(source)
    if "Solution" in classes:
        return "Solution", _with_imports(source)
    if classes:
        # A single non-Solution class: keep it but report its real name so the
        # harness can instantiate it.
        return classes[0], _with_imports(source)
    return "Solution", _with_imports("class Solution {\n" + source + "\n}")


def _with_imports(source: str) -> str:
    """Ensure the common ``java.util`` imports are present."""
    header = []
    if not re.search(r"^\s*import\s+java\.util\.\*;", source, flags=re.MULTILINE):
        header.append("import java.util.*;")
    if not re.search(r"^\s*import\s+java\.lang\.reflect\.\*;", source, flags=re.MULTILINE):
        header.append("import java.lang.reflect.*;")
    return "\n".join(header + [source]) if header else source


# ---------------------------------------------------------------------------
# Java harness pieces
# ---------------------------------------------------------------------------

CHECK_HELPER_SOURCE = r"""
import java.util.*;
import java.lang.reflect.*;

/** Structural, tolerance-aware equality helpers injected by SemTrans. */
class SemTransCheck {
    static final double TOL = 1e-6;

    static boolean numClose(Object a, Object b) {
        double x = ((Number) a).doubleValue();
        double y = ((Number) b).doubleValue();
        if (Double.isNaN(x) || Double.isNaN(y)) {
            return Double.isNaN(x) && Double.isNaN(y);
        }
        if (Double.isInfinite(x) || Double.isInfinite(y)) {
            return x == y;
        }
        return Math.abs(x - y) <= TOL * Math.max(1.0, Math.max(Math.abs(x), Math.abs(y)));
    }

    static List<Object> elems(Object o) {
        if (o == null) {
            return null;
        }
        if (o.getClass().isArray()) {
            int n = Array.getLength(o);
            List<Object> out = new ArrayList<Object>(n);
            for (int i = 0; i < n; i++) {
                out.add(Array.get(o, i));
            }
            return out;
        }
        if (o instanceof Collection) {
            List<Object> out = new ArrayList<Object>();
            for (Object e : (Collection<?>) o) {
                out.add(e);
            }
            return out;
        }
        return null;
    }

    static boolean same(Object a, Object b) {
        if (a == null && b == null) {
            return true;
        }
        if (a == null || b == null) {
            return false;
        }
        if (a instanceof Number && b instanceof Number) {
            return numClose(a, b);
        }
        List<Object> ea = elems(a);
        List<Object> eb = elems(b);
        if (ea != null && eb != null) {
            if (ea.size() != eb.size()) {
                return false;
            }
            for (int i = 0; i < ea.size(); i++) {
                if (!same(ea.get(i), eb.get(i))) {
                    return false;
                }
            }
            return true;
        }
        if (ea == null && eb != null || ea != null && eb == null) {
            return false;
        }
        return a.equals(b);
    }

    static String render(Object o) {
        if (o == null) {
            return "null";
        }
        List<Object> e = elems(o);
        if (e != null) {
            StringBuilder sb = new StringBuilder("[");
            for (int i = 0; i < e.size(); i++) {
                if (i > 0) {
                    sb.append(", ");
                }
                sb.append(render(e.get(i)));
            }
            return sb.append("]").toString();
        }
        return String.valueOf(o);
    }

    static void check(String name, Object actual, Object expected) {
        if (same(actual, expected)) {
            System.out.println("[SEMTRANS] PASS " + name);
        } else {
            System.out.println("[SEMTRANS] FAIL " + name
                    + " | expected=" + render(expected)
                    + " | actual=" + render(actual));
            System.exit(1);
        }
    }

    static String capture(Runnable body) {
        java.io.ByteArrayOutputStream buf = new java.io.ByteArrayOutputStream();
        java.io.PrintStream old = System.out;
        try {
            System.setOut(new java.io.PrintStream(buf, true));
            body.run();
        } finally {
            System.setOut(old);
        }
        return buf.toString();
    }

    static String normalise(String s) {
        if (s == null) {
            return "";
        }
        return s.trim().replaceAll("\\s+", " ");
    }

    static void checkOutput(String name, String actual, String expected) {
        if (normalise(actual).equals(normalise(expected))) {
            System.out.println("[SEMTRANS] PASS " + name);
        } else {
            System.out.println("[SEMTRANS] FAIL " + name
                    + " | expected stdout=" + render(normalise(expected))
                    + " | actual stdout=" + render(normalise(actual)));
            System.exit(1);
        }
    }
}
"""

MAIN_CLASS_NAME = "SemTransTestMain"


def generate_test_main(
    test_cases: Sequence[Dict],
    solution_class: str = "Solution",
    main_class: str = MAIN_CLASS_NAME,
) -> str:
    """
    Build a ``Main`` class whose assertions encode ``test_cases``.

    Args:
        test_cases: Sequence of test-case dictionaries.  Each entry must contain
            either ``call`` + ``expected`` (return-value comparison) or
            ``call`` + ``stdout`` (captured-stdout comparison).  An optional
            ``name`` overrides the generated test label.
        solution_class: Name of the generated class to instantiate.
        main_class: Name of the test ``Main`` class to emit.

    Returns:
        Java source of the test class.

    Raises:
        ValueError: If a test case lacks the required keys.
    """
    lines: List[str] = [
        "import java.util.*;",
        "import java.lang.reflect.*;",
        "",
        f"public class {main_class} {{",
        "    public static void main(String[] args) {",
        f"        {solution_class} s = new {solution_class}();",
    ]
    for index, case in enumerate(test_cases):
        name = str(case.get("name", f"t{index}"))
        call = case.get("call")
        if "stdout" in case:
            if not call:
                raise ValueError(f"test case {name!r} has 'stdout' but no 'call'")
            expected = str(case["stdout"])
            lines.append(
                f'        SemTransCheck.checkOutput("{name}", '
                f"SemTransCheck.capture(() -> {{ {call}; }}), {_java_string(expected)});"
            )
        elif "expected" in case:
            if not call:
                raise ValueError(f"test case {name!r} has 'expected' but no 'call'")
            expected = str(case["expected"])
            lines.append(
                f'        SemTransCheck.check("{name}", (Object)({call}), (Object)({expected}));'
            )
        else:
            raise ValueError(
                f"test case {name!r} must provide 'expected' or 'stdout'"
            )
    lines.extend(
        [
            '        System.out.println("[SEMTRANS] ALL_PASSED");',
            "    }",
            "}",
            "",
        ]
    )
    return "\n".join(lines)


def _java_string(value: str) -> str:
    """Escape a Python string into a Java string literal."""
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


# ---------------------------------------------------------------------------
# Compilation / execution primitives
# ---------------------------------------------------------------------------

def _run(
    command: Sequence[str],
    cwd: str,
    timeout: float,
    stdin: Optional[str] = None,
) -> Tuple[int, str, str, bool]:
    """Run a subprocess, returning (returncode, stdout, stderr, timed_out)."""
    try:
        completed = subprocess.run(
            list(command),
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
            input=stdin,
        )
        return completed.returncode, completed.stdout, completed.stderr, False
    except subprocess.TimeoutExpired as exc:
        stdout = exc.stdout or ""
        stderr = exc.stderr or ""
        if isinstance(stdout, bytes):
            stdout = stdout.decode("utf-8", "replace")
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", "replace")
        return -1, stdout, stderr, True
    except FileNotFoundError as exc:  # javac / java missing
        return -1, "", str(exc), False


def _sanitize_unicode(text: str) -> str:
    """
    Replace lone surrogates so model output can always be written as UTF-8.

    High-temperature sampling occasionally emits unpaired surrogate code
    points; they are never valid Java, so replacing them (``?``) changes no
    compilable program while preventing a hard crash of the verifier.
    """
    return text.encode("utf-8", "replace").decode("utf-8")


def compile_sources(
    sources: Dict[str, str],
    workdir: str,
    timeout: float = DEFAULT_COMPILE_TIMEOUT,
) -> Tuple[bool, str, str]:
    """
    Compile a set of ``{filename: source}`` pairs inside ``workdir``.

    Returns:
        Tuple of (success, compiler stdout+stderr, error output).
    """
    for filename, source in sources.items():
        path = os.path.join(workdir, filename)
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(_sanitize_unicode(source))

    java_files = [name for name in sources if name.endswith(".java")]
    returncode, stdout, stderr, timed_out = _run(
        ["javac", "-encoding", "UTF-8", "-d", workdir, *java_files],
        cwd=workdir,
        timeout=timeout,
    )
    if timed_out:
        return False, stdout + stderr, "javac timed out"
    if returncode != 0:
        return False, stdout + stderr, stderr or stdout
    return True, stdout + stderr, ""


def run_java(
    main_class: str,
    workdir: str,
    timeout: float = DEFAULT_RUN_TIMEOUT,
    stdin: Optional[str] = None,
) -> Tuple[int, str, str, bool]:
    """Execute ``main_class`` with the classpath rooted at ``workdir``."""
    return _run(
        ["java", "-XX:+UseSerialGC", "-Xss16m", "-cp", workdir, main_class],
        cwd=workdir,
        timeout=timeout,
        stdin=stdin,
    )


def run_java_stdio_tests(
    code: str,
    test_cases: Sequence[Dict],
    compile_timeout: float = DEFAULT_COMPILE_TIMEOUT,
    run_timeout: float = DEFAULT_RUN_TIMEOUT,
) -> JavaTestResult:
    """Compile a complete Java program once and run each supplied stdin case.

    Comparison normalizes CRLF and ignores trailing whitespace on each line,
    while preserving line boundaries and internal whitespace. No numerical
    tolerance or output generated by a reference program is substituted.
    """
    if not test_cases:
        return JavaTestResult(success=False, error_type=INVALID_OUTPUT, message="no stdin tests")
    source = _PACKAGE_DECL.sub("", extract_java_code(code)).strip()
    public = re.search(r"\bpublic\s+(?:(?:final|abstract)\s+)*class\s+(\w+)", source)
    classes = _CLASS_DECL.findall(source)
    class_name = public.group(1) if public else (classes[0] if classes else "")
    if not class_name or not re.search(r"\bstatic\s+(?:(?:final|synchronized|strictfp)\s+)*void\s+main\s*\(", source):
        return JavaTestResult(success=False, error_type=INVALID_OUTPUT, message="expected a Java program with static void main")

    def normalize(value: str) -> str:
        return "\n".join(line.rstrip() for line in value.replace("\r\n", "\n").splitlines()).rstrip()

    with tempfile.TemporaryDirectory(prefix="semtrans_stdio_") as workdir:
        ok, _, error = compile_sources({f"{class_name}.java": source}, workdir, timeout=compile_timeout)
        if not ok:
            return JavaTestResult(success=False, error_type=COMPILATION_ERROR, compile_output=error)
        per_test: Dict[str, bool] = {}
        for index, test in enumerate(test_cases):
            if "stdin" not in test or "stdout" not in test:
                return JavaTestResult(success=False, error_type=INVALID_OUTPUT, message="stdin/stdout pair required")
            name = str(test.get("name", index))
            status, stdout, stderr, timed_out = run_java(
                class_name, workdir, timeout=run_timeout, stdin=str(test["stdin"])
            )
            if timed_out or status != 0:
                return JavaTestResult(
                    success=False,
                    error_type=TIMEOUT_ERROR if timed_out else RUNTIME_ERROR,
                    failing_test=name, stdout=stdout, stderr=stderr, per_test=per_test,
                )
            passed = normalize(stdout) == normalize(str(test["stdout"]))
            per_test[name] = passed
            if not passed:
                return JavaTestResult(
                    success=False, error_type=TEST_FAILURE, failing_test=name,
                    message=f"expected stdout: {str(test['stdout'])[:400]!r}",
                    stdout=stdout, stderr=stderr, per_test=per_test,
                )
        return JavaTestResult(success=True, per_test=per_test)


def classify_runtime_failure(stdout: str, stderr: str) -> str:
    """Map a non-zero ``java`` exit to a coarse error category."""
    combined = f"{stdout}\n{stderr}"
    if "[SEMTRANS] FAIL" in combined or "AssertionError" in combined:
        return TEST_FAILURE
    return RUNTIME_ERROR


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def run_java_tests(
    code: str,
    test_cases: Sequence[Dict],
    compile_timeout: float = DEFAULT_COMPILE_TIMEOUT,
    run_timeout: float = DEFAULT_RUN_TIMEOUT,
) -> JavaTestResult:
    """
    Compile ``code`` and verify it against ``test_cases``.

    Args:
        code: Candidate Java source (a class, typically ``Solution``).
        test_cases: Return-value or stdout test cases (see module docstring).
        compile_timeout: ``javac`` timeout in seconds.
        run_timeout: ``java`` timeout in seconds.

    Returns:
        A :class:`JavaTestResult` describing the first failure, if any.
    """
    if not test_cases:
        return JavaTestResult(
            success=False,
            error_type=INVALID_OUTPUT,
            message="no test cases supplied; refusing to report a pass",
        )
    if not java_available():
        return JavaTestResult(
            success=False,
            error_type=RUNTIME_ERROR,
            message="javac/java not found on PATH",
        )

    class_name, solution_source = prepare_solution_source(code)
    try:
        main_source = generate_test_main(test_cases, solution_class=class_name)
    except ValueError as exc:
        return JavaTestResult(
            success=False, error_type=INVALID_OUTPUT, message=str(exc)
        )

    with tempfile.TemporaryDirectory(prefix="semtrans_java_") as workdir:
        sources = {
            f"{class_name}.java": solution_source,
            "SemTransCheck.java": CHECK_HELPER_SOURCE,
            f"{MAIN_CLASS_NAME}.java": main_source,
        }
        ok, output, error = compile_sources(sources, workdir, timeout=compile_timeout)
        if not ok:
            return JavaTestResult(
                success=False,
                error_type=COMPILATION_ERROR,
                message="javac failed",
                compile_output=_compact_javac(error),
            )

        returncode, stdout, stderr, timed_out = run_java(
            MAIN_CLASS_NAME, workdir, timeout=run_timeout
        )
        if timed_out:
            return JavaTestResult(
                success=False,
                error_type=TIMEOUT_ERROR,
                message=f"java exceeded {run_timeout}s",
                stdout=stdout,
                stderr=stderr,
            )
        if returncode != 0:
            error_type = classify_runtime_failure(stdout, stderr)
            return JavaTestResult(
                success=False,
                error_type=error_type,
                message="test execution failed",
                failing_test=_failing_test_name(stdout),
                stdout=stdout,
                stderr=stderr,
            )
        if "[SEMTRANS] ALL_PASSED" not in stdout:
            return JavaTestResult(
                success=False,
                error_type=INVALID_OUTPUT,
                message="test harness did not report completion",
                stdout=stdout,
                stderr=stderr,
            )
        per_test = {
            line.split()[2]: True
            for line in stdout.splitlines()
            if line.startswith("[SEMTRANS] PASS")
        }
        return JavaTestResult(success=True, stdout=stdout, per_test=per_test)


def run_java_main_test(
    solution_source: str,
    main_source: str,
    compile_timeout: float = DEFAULT_COMPILE_TIMEOUT,
    run_timeout: float = DEFAULT_RUN_TIMEOUT,
    main_class: str = "Main",
) -> JavaTestResult:
    """
    Compile a solution against a complete, externally supplied ``Main`` class.

    This is the HumanEval-X code path: the benchmark ships a ``Main`` whose body
    throws ``AssertionError`` when any check fails, so the process exit status
    is the pass/fail signal.

    Args:
        solution_source: Candidate Java source declaring ``class Solution``.
        main_source: Harness source declaring ``class Main``.
        compile_timeout: ``javac`` timeout in seconds.
        run_timeout: ``java`` timeout in seconds.
        main_class: Name of the class holding ``main``.

    Returns:
        A :class:`JavaTestResult`.
    """
    if not java_available():
        return JavaTestResult(
            success=False, error_type=RUNTIME_ERROR, message="javac/java not found"
        )

    class_name, solution = prepare_solution_source(solution_source)
    if class_name != "Solution":
        # The benchmark harness instantiates ``Solution``; rebrand the class so
        # the harness compiles, which is what a grader would do for a fixed
        # interface.
        solution = re.sub(
            rf"\bclass\s+{re.escape(class_name)}\b", "class Solution", solution
        )

    # Benchmark harnesses assume the imports declared by the task's
    # ``declaration`` block, which the model is not asked to repeat.
    main_with_imports = _with_imports(main_source)

    with tempfile.TemporaryDirectory(prefix="semtrans_hex_") as workdir:
        sources = {
            "Solution.java": solution,
            f"{main_class}.java": main_with_imports,
        }
        ok, _, error = compile_sources(sources, workdir, timeout=compile_timeout)
        if not ok:
            return JavaTestResult(
                success=False,
                error_type=COMPILATION_ERROR,
                compile_output=_compact_javac(error),
                message="javac failed",
            )
        returncode, stdout, stderr, timed_out = run_java(
            main_class, workdir, timeout=run_timeout
        )
        if timed_out:
            return JavaTestResult(
                success=False,
                error_type=TIMEOUT_ERROR,
                message=f"java exceeded {run_timeout}s",
                stdout=stdout,
                stderr=stderr,
            )
        if returncode != 0:
            return JavaTestResult(
                success=False,
                error_type=classify_runtime_failure(stdout, stderr),
                message="test execution failed",
                stdout=stdout,
                stderr=stderr,
            )
        return JavaTestResult(success=True, stdout=stdout, stderr=stderr)


def _compact_javac(output: str, max_lines: int = 40) -> str:
    """Trim ``javac`` noise so the text fits in a repair prompt."""
    if not output:
        return ""
    lines = [line for line in output.splitlines() if line.strip()]
    # Prefer error lines with their file/position context.
    interesting: List[str] = []
    for line in lines:
        if "error:" in line or line.lstrip().startswith("^") or "symbol" in line:
            interesting.append(line)
    if not interesting:
        interesting = lines
    return "\n".join(interesting[:max_lines])


def _failing_test_name(stdout: str) -> Optional[str]:
    """Extract the test label from a ``[SEMTRANS] FAIL <name>`` line."""
    for line in stdout.splitlines():
        if line.startswith("[SEMTRANS] FAIL"):
            parts = line.split()
            if len(parts) >= 3:
                return parts[2]
    return None


def execute_java_test(workdir: str, test: Dict) -> bool:
    """
    Execute a single test case against an already-compiled ``Solution``.

    Kept for API compatibility with the original skeleton; new code should use
    :func:`run_java_tests`, which compiles and runs the whole batch in one JVM.

    Args:
        workdir: Directory containing a compiled ``Solution.class``.
        test: A single test-case dictionary.

    Returns:
        True when the test passes.
    """
    main_source = generate_test_main([test])
    path = os.path.join(workdir, f"{MAIN_CLASS_NAME}.java")
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(main_source)
    returncode, stdout, stderr, timed_out = _run(
        ["javac", "-encoding", "UTF-8", "-cp", workdir, "-d", workdir, path],
        cwd=workdir,
        timeout=DEFAULT_COMPILE_TIMEOUT,
    )
    if returncode != 0:
        return False
    returncode, stdout, stderr, timed_out = run_java(MAIN_CLASS_NAME, workdir)
    return returncode == 0 and not timed_out
