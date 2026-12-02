"""Construct Python test harnesses whose expected values come from real Java execution."""

from __future__ import annotations

import ast
import json
import keyword
import re
import tempfile
from typing import Any, Dict, List, Sequence, Tuple

from semtrans.utils.java_runner import (
    compile_sources,
    extract_java_code,
    prepare_solution_source,
    run_java,
)

_TARGET = re.compile(r"SEMCODER_TARGET:\s*([A-Za-z_$][\w$]*)")
_JAVA_BLOCK = re.compile(r"\[JAVA\]\s*(.*?)\s*\[/JAVA\]", re.DOTALL)


def javax_task_type(record: Dict[str, Any]) -> str:
    populated = [name for name in ("nl", "fwd_mnl", "bwd_mnl") if str(record.get(name, "")).strip()]
    if len(populated) != 1:
        raise ValueError("JavaX record must populate exactly one task field")
    return populated[0]


def extract_javax_source(record: Dict[str, Any]) -> Tuple[str, str]:
    """Return ``(task_type, Java source)`` from any JavaX record variant."""
    task_type = javax_task_type(record)
    text = str(record["response"] if task_type == "nl" else record[task_type])
    tagged = _JAVA_BLOCK.search(text)
    if tagged:
        text = tagged.group(1)
    source = extract_java_code(text)
    if "class " not in source:
        raise ValueError("JavaX record does not contain a Java class")
    return task_type, source


def javax_target_name(source: str) -> str:
    match = _TARGET.search(source)
    if not match:
        raise ValueError("Java source has no SEMCODER_TARGET marker")
    return match.group(1)


def _json_value(value: Any, label: str) -> None:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must contain only finite JSON values") from exc


def validate_java_python_test_spec(spec: Dict[str, Any], target_name: str) -> None:
    """Validate GLM's interface, tests and reference Python implementation."""
    if not isinstance(spec, dict):
        raise ValueError("GLM response must be a JSON object")
    required = (
        "java_function_name", "python_function_name", "python_interface",
        "parameters", "tests", "reference_python",
    )
    missing = [key for key in required if key not in spec]
    if missing:
        raise ValueError("missing fields: " + ", ".join(missing))
    if spec["java_function_name"] != target_name or spec["python_function_name"] != target_name:
        raise ValueError("Python and Java function names must preserve SEMCODER_TARGET")
    if not target_name.isidentifier() or keyword.iskeyword(target_name):
        raise ValueError("target method is not a valid Python identifier")
    if target_name not in str(spec["python_interface"]):
        raise ValueError("python_interface does not name the target method")
    parameters = spec["parameters"]
    tests = spec["tests"]
    if not isinstance(parameters, list):
        raise ValueError("parameters must be a list")
    names = []
    for parameter in parameters:
        if not isinstance(parameter, dict) or not parameter.get("name") or not parameter.get("python_type"):
            raise ValueError("each parameter needs name and python_type")
        name = str(parameter["name"])
        if not name.isidentifier() or keyword.iskeyword(name) or name == "self":
            raise ValueError(f"invalid Python parameter name: {name}")
        names.append(name)
    if len(set(names)) != len(names):
        raise ValueError("duplicate Python parameter names")
    if not isinstance(tests, list) or not 1 <= len(tests) <= 5:
        raise ValueError("tests must contain between one and five cases")
    for index, test in enumerate(tests):
        if not isinstance(test, dict):
            raise ValueError("each test must be an object")
        java_arguments = test.get("java_arguments")
        python_arguments = test.get("python_arguments")
        if not isinstance(java_arguments, list) or len(java_arguments) != len(parameters):
            raise ValueError(f"test {index} has the wrong Java argument count")
        if not all(isinstance(value, str) and value.strip() for value in java_arguments):
            raise ValueError(f"test {index} contains an empty Java argument")
        if not isinstance(python_arguments, list) or len(python_arguments) != len(parameters):
            raise ValueError(f"test {index} has the wrong Python argument count")
        _json_value(python_arguments, f"test {index} arguments")
    try:
        tree = ast.parse(str(spec["reference_python"]))
    except SyntaxError as exc:
        raise ValueError(f"reference_python is invalid: {exc}") from exc
    solution = next(
        (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Solution"),
        None,
    )
    if solution is None or not any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == target_name
        for node in solution.body
    ):
        raise ValueError("reference_python must define class Solution and the target method")


_ORACLE_HELPERS = r"""
import java.util.*;
import java.lang.reflect.*;

public class JavaXOracle {
    static String quote(String value) {
        StringBuilder out = new StringBuilder("\"");
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            switch (c) {
                case '\"': out.append("\\\""); break;
                case '\\': out.append("\\\\"); break;
                case '\b': out.append("\\b"); break;
                case '\f': out.append("\\f"); break;
                case '\n': out.append("\\n"); break;
                case '\r': out.append("\\r"); break;
                case '\t': out.append("\\t"); break;
                default:
                    if (c < 0x20) out.append(String.format("\\u%04x", (int) c));
                    else out.append(c);
            }
        }
        return out.append("\"").toString();
    }

    static String toJson(Object value) {
        if (value == null) return "null";
        if (value instanceof String || value instanceof Character || value instanceof Enum) {
            return quote(String.valueOf(value));
        }
        if (value instanceof Boolean) return value.toString();
        if (value instanceof Number) {
            if (value instanceof Double && !Double.isFinite((Double) value)) {
                throw new IllegalArgumentException("non-finite floating-point output is unsupported");
            }
            if (value instanceof Float && !Float.isFinite((Float) value)) {
                throw new IllegalArgumentException("non-finite floating-point output is unsupported");
            }
            return value.toString();
        }
        if (value.getClass().isArray()) {
            StringBuilder out = new StringBuilder("[");
            for (int i = 0; i < Array.getLength(value); i++) {
                if (i > 0) out.append(',');
                out.append(toJson(Array.get(value, i)));
            }
            return out.append(']').toString();
        }
        if (value instanceof Map) {
            StringBuilder out = new StringBuilder("{");
            boolean first = true;
            for (Object item : ((Map<?, ?>) value).entrySet()) {
                Map.Entry<?, ?> entry = (Map.Entry<?, ?>) item;
                if (!first) out.append(',');
                first = false;
                out.append(quote(String.valueOf(entry.getKey()))).append(':').append(toJson(entry.getValue()));
            }
            return out.append('}').toString();
        }
        if (value instanceof Iterable) {
            StringBuilder out = new StringBuilder("[");
            boolean first = true;
            for (Object item : (Iterable<?>) value) {
                if (!first) out.append(',');
                first = false;
                out.append(toJson(item));
            }
            return out.append(']').toString();
        }
        throw new IllegalArgumentException("unsupported return type: " + value.getClass().getName());
    }
"""


def render_java_oracle(spec: Dict[str, Any], class_name: str = "Solution") -> str:
    """Render a Java main class that prints actual return values as JSON."""
    lines = [_ORACLE_HELPERS, "", "    public static void main(String[] args) {", "        try {"]
    target = spec["java_function_name"]
    for index, test in enumerate(spec["tests"]):
        arguments = ", ".join(test["java_arguments"])
        lines.append(
            f'            System.out.println("CASE_{index}:" + toJson({class_name}.{target}({arguments})));'
        )
    lines.extend([
        '            System.out.println("ALL_REFERENCE_CASES_EXECUTED");',
        "        } catch (Throwable error) {",
        "            error.printStackTrace();",
        "            System.exit(2);",
        "        }",
        "    }",
        "}",
    ])
    return "\n".join(lines) + "\n"


def execute_java_oracle(
    source: str,
    spec: Dict[str, Any],
    compile_timeout: float = 60,
    run_timeout: float = 20,
) -> Tuple[List[Any], Dict[str, Any]]:
    """Compile and run Java, returning one measured expected value per test."""
    class_name, prepared = prepare_solution_source(source)
    driver = render_java_oracle(spec, class_name=class_name)
    with tempfile.TemporaryDirectory(prefix="semtrans_javax_oracle_") as workdir:
        ok, output, error = compile_sources(
            {f"{class_name}.java": prepared, "JavaXOracle.java": driver},
            workdir,
            timeout=compile_timeout,
        )
        if not ok:
            raise ValueError("Java reference compilation failed:\n" + (error or output)[-6000:])
        status, stdout, stderr, timed_out = run_java("JavaXOracle", workdir, timeout=run_timeout)
        if timed_out or status != 0 or "ALL_REFERENCE_CASES_EXECUTED" not in stdout:
            raise ValueError(
                "Java reference execution failed:\n" + (stdout + "\n" + stderr)[-6000:]
            )
        expected = []
        for index in range(len(spec["tests"])):
            prefix = f"CASE_{index}:"
            matches = [line[len(prefix):] for line in stdout.splitlines() if line.startswith(prefix)]
            if len(matches) != 1:
                raise ValueError(f"Java reference did not return exactly one value for case {index}")
            try:
                value = json.loads(
                    matches[0],
                    parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)),
                )
            except (json.JSONDecodeError, ValueError) as exc:
                raise ValueError(f"Java reference returned invalid JSON for case {index}") from exc
            _json_value(value, f"Java expected value {index}")
            expected.append(value)
        return expected, {
            "success": True,
            "error_type": "success",
            "message": "Java reference executed every test input",
            "stdout": stdout[-2000:],
            "stderr": stderr[-2000:],
        }


def render_python_test_harness(spec: Dict[str, Any], expected_values: Sequence[Any]) -> str:
    """Render Python assertions using expected values measured from Java."""
    if len(expected_values) != len(spec["tests"]):
        raise ValueError("one measured Java expected value is required per test")
    lines = [
        "import math",
        "import numbers",
        "",
        "def _semtrans_equal(actual, expected):",
        "    if isinstance(actual, bool) or isinstance(expected, bool):",
        "        return type(actual) is type(expected) and actual == expected",
        "    if isinstance(actual, numbers.Real) and isinstance(expected, numbers.Real):",
        "        if math.isnan(actual) or math.isnan(expected):",
        "            return math.isnan(actual) and math.isnan(expected)",
        "        if math.isinf(actual) or math.isinf(expected):",
        "            return actual == expected",
        "        return abs(actual - expected) <= 1e-6 * max(1.0, abs(actual), abs(expected))",
        "    if isinstance(expected, list):",
        "        return isinstance(actual, list) and len(actual) == len(expected) and all(",
        "            _semtrans_equal(a, e) for a, e in zip(actual, expected))",
        "    if isinstance(expected, dict):",
        "        return isinstance(actual, dict) and actual.keys() == expected.keys() and all(",
        "            _semtrans_equal(actual[k], expected[k]) for k in expected)",
        "    return actual == expected",
        "",
        "solution = Solution()",
    ]
    target = spec["python_function_name"]
    for index, (test, expected) in enumerate(zip(spec["tests"], expected_values)):
        arguments = ", ".join(repr(value) for value in test["python_arguments"])
        lines.extend([
            f"actual_{index} = solution.{target}({arguments})",
            f"expected_{index} = {repr(expected)}",
            f"if not _semtrans_equal(actual_{index}, expected_{index}):",
            f"    raise AssertionError('Test {index} failed: expected %r, got %r' % (expected_{index}, actual_{index}))",
        ])
    lines.append("print('ALL_TESTS_PASSED')")
    return "\n".join(lines) + "\n"
