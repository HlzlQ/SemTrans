"""
Rule-based translation of Python unit tests into Java test cases.

The Stage III task pool (D2) ships Python assertions such as::

    assert filter_strings_by_prefix(["apple", "banana"], "ap") == ["apple"]

Verification, however, must happen on the *Java* side.  This module performs the
rule-based transformation described in the paper: the left-hand side call is
rewritten as a Java invocation on a ``Solution`` instance, and the expected
value is materialised as a Java expression whose runtime value is compared with
:class:`semtrans.utils.java_runner.SemTransCheck`.

Because a Python list can map to several Java types (``List<Integer>``,
``int[]``, ``LinkedList<Integer>`` ...), each test case is emitted in several
*argument styles*.  The verifier compiles the candidate against each style and
uses the first style that compiles, so the harness adapts to the signature the
model actually produced instead of imposing one fixed signature.

Expected values are not taken on trust: :func:`evaluate_reference_outputs`
executes the reference Python program in a subprocess and returns the concrete
values, which are then serialised as Java literals.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

SUPPORTED_STYLES: Tuple[str, ...] = ("list", "array", "linkedlist")

#: Method-name conventions.  D2 fixes no Java signature, so a translation may use
#: the Python name verbatim (``max_subarray_sum``) or the idiomatic Java form
#: (``maxSubarraySum``).  Both are accepted; the semantics still has to be right.
SUPPORTED_NAME_STYLES: Tuple[str, ...] = ("snake_case", "camelCase")

_EVAL_SCRIPT = r"""
import ast, json, sys, io, contextlib

payload = json.loads(sys.stdin.read())
source = payload["source"]
exprs = payload["exprs"]
results = []

namespace = {"__name__": "__semtrans__"}
buffer = io.StringIO()
try:
    with contextlib.redirect_stdout(buffer):
        exec(compile(source, "<reference>", "exec"), namespace)
    for expr in exprs:
        try:
            value = eval(compile(expr, "<expr>", "eval"), namespace)
            results.append({"ok": True, "value": repr(value), "type": type(value).__name__})
        except Exception as exc:
            results.append({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
except Exception as exc:
    results.append({"ok": False, "error": f"reference program failed: {type(exc).__name__}: {exc}"})

print(json.dumps({"results": results, "stdout": buffer.getvalue()}))
"""


@dataclass
class ParsedAssert:
    """A single assertion decomposed into its call and expected-value parts."""

    source: str
    call: str
    expected_expr: Optional[str]
    expected_stdout: Optional[str] = None
    negated: bool = False


def parse_python_assert(assert_source: str) -> Optional[ParsedAssert]:
    """
    Decompose a Python assertion into a call and an expected-value expression.

    Supported forms::

        assert f(args) == value
        assert f(args)
        assert not f(args)
        assert f(args) is True

    Args:
        assert_source: A single assertion statement.

    Returns:
        The parsed assertion, or ``None`` when the statement is not supported.
    """
    text = assert_source.strip()
    if not text:
        return None
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None
    if not tree.body or not isinstance(tree.body[0], ast.Assert):
        return None

    test = tree.body[0].test
    negated = False
    expected: Optional[str] = None

    if isinstance(test, ast.Compare) and len(test.ops) == 1:
        left, op, right = test.left, test.ops[0], test.comparators[0]
        if isinstance(op, (ast.Eq, ast.Is)):
            call_node, expected_node = left, right
        elif isinstance(op, (ast.NotEq, ast.IsNot)):
            call_node, expected_node = left, right
            negated = True
        else:
            return None
        if not isinstance(call_node, ast.Call):
            # ``value == f(...)`` is also common; accept the mirrored form.
            if isinstance(right, ast.Call) and isinstance(op, ast.Eq):
                call_node, expected_node = right, left
            else:
                return None
        expected = ast.unparse(expected_node)
    elif isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        operand = test.operand
        if not isinstance(operand, ast.Call):
            return None
        call_node, expected, negated = operand, "False", False
        negated = False  # ``assert not f(x)`` means f(x) must be falsy
        expected = "False"
    elif isinstance(test, ast.Call):
        call_node, expected = test, "True"
    else:
        return None

    assert isinstance(call_node, ast.Call)
    try:
        call_text = ast.unparse(call_node)
    except Exception:
        return None
    return ParsedAssert(
        source=text, call=call_text, expected_expr=expected, negated=negated
    )


def evaluate_reference_outputs(
    python_source: str,
    expressions: Sequence[str],
    timeout: float = 20.0,
    python_executable: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluate expressions against a reference Python program in a subprocess.

    Args:
        python_source: Reference implementation.
        expressions: Expressions to evaluate (typically expected-value sides).
        timeout: Subprocess timeout in seconds.
        python_executable: Interpreter to use; defaults to the current one.

    Returns:
        Dict with ``results`` (one entry per expression) and ``stdout``.
    """
    payload = json.dumps({"source": python_source, "exprs": list(expressions)})
    try:
        completed = subprocess.run(
            [python_executable or sys.executable, "-I", "-c", _EVAL_SCRIPT],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"results": [], "stdout": "", "error": "reference execution timed out"}
    if completed.returncode != 0:
        return {
            "results": [],
            "stdout": "",
            "error": (completed.stderr or "reference execution failed")[-2000:],
        }
    try:
        data = json.loads(completed.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, IndexError):
        return {"results": [], "stdout": "", "error": "unparseable reference output"}
    for entry in data.get("results", []):
        if entry.get("ok"):
            entry["value_literal"] = entry.get("value")
    return data


def python_literal_to_java(value: Any, style: str = "list") -> str:
    """
    Serialise a Python value to a Java expression.

    Args:
        value: A value produced by ``eval`` in the reference program.
        style: Container style, one of ``list``, ``array``, ``linkedlist``.

    Returns:
        A Java expression that evaluates to an equivalent value.

    Raises:
        ValueError: For unsupported styles or value types.
    """
    if style not in SUPPORTED_STYLES:
        raise ValueError(f"unsupported style: {style}")

    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        if value > 2**31 - 1 or value < -(2**31):
            return f"{value}L"
        return str(value)
    if isinstance(value, float):
        if value != value:
            return "Double.NaN"
        if value == float("inf"):
            return "Double.POSITIVE_INFINITY"
        if value == float("-inf"):
            return "Double.NEGATIVE_INFINITY"
        return f"{value!r}"
    if isinstance(value, str):
        return _java_string(value)
    if isinstance(value, (list, tuple, set, frozenset)):
        items = list(value)
        element_exprs = [python_literal_to_java(item, style="list") for item in items]
        if style == "array":
            return _infer_array_literal(element_exprs, "array")
        if style == "linkedlist":
            return f"new LinkedList<>(Arrays.asList({', '.join(element_exprs)}))"
        return f"new ArrayList<>(Arrays.asList({', '.join(element_exprs)}))"
    if isinstance(value, dict):
        entries = [
            f"{python_literal_to_java(k, style='list')}, {python_literal_to_java(v, style='list')}"
            for k, v in value.items()
        ]
        return f"new LinkedHashMap<>(Map.ofEntries({', '.join('Map.entry(' + e + ')' for e in entries)}))"
    if isinstance(value, (bytes, bytearray)):
        # No faithful Java literal exists for arbitrary bytes; the task is skipped
        # rather than given a wrong expectation.
        raise ValueError("bytes literals have no Java analogue")
    if isinstance(value, (set, frozenset)):
        raise ValueError("unordered containers cannot be compared order-sensitively")
    if isinstance(value, complex):
        raise ValueError("complex literals have no Java analogue")
    raise ValueError(f"unsupported literal type: {type(value).__name__}")


def _infer_array_literal(element_exprs: Sequence[str], style: str) -> str:
    """Build an array literal, inferring the element type from the literals."""
    if not element_exprs:
        return "new Object[0]"
    sample = element_exprs[0]
    if sample in ("true", "false"):
        kind = "boolean"
    elif sample.startswith('"'):
        kind = "String"
    elif sample.endswith("L") or ("." in sample and not sample.startswith("new")):
        kind = "double" if "." in sample or "NaN" in sample or "Infinity" in sample else "long"
    elif sample.lstrip("-").isdigit():
        kind = "int"
    else:
        kind = "Object"
    return f"new {kind}[]{{{', '.join(element_exprs)}}}"


def _java_string(value: str) -> str:
    """Escape a Python string as a Java string literal."""
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _read_literal(literal_repr: str) -> Any:
    """Convert ``repr`` output produced by the reference run back into a value."""
    try:
        return ast.literal_eval(literal_repr)
    except (ValueError, SyntaxError):
        return None


def to_camel_case(name: str) -> str:
    """
    Convert a ``snake_case`` identifier to ``camelCase``.

    Args:
        name: Identifier.

    Returns:
        The camelCase form (names without underscores are returned unchanged).
    """
    parts = [part for part in name.split("_") if part]
    if len(parts) <= 1:
        return name
    return parts[0] + "".join(part[:1].upper() + part[1:] for part in parts[1:])


def _call_to_java(
    call_text: str,
    style: str,
    solution_var: str = "s",
    literal_overrides: Optional[Dict[int, Any]] = None,
    name_style: str = "snake_case",
) -> Optional[str]:
    """
    Rewrite a Python call into a Java invocation.

    Only literal arguments are rewritten; anything else is passed through
    unchanged, which keeps simple expressions (``a + 1``) working.

    Args:
        call_text: Python call expression as text.
        style: Argument container style.
        solution_var: Name of the ``Solution`` variable in the harness.
        literal_overrides: Optional mapping ``argument index -> Python value``
            used when the argument was evaluated by the reference run.

    Returns:
        The Java call expression, or ``None`` if it cannot be rewritten.
    """
    try:
        node = ast.parse(call_text, mode="eval").body
    except SyntaxError:
        return None
    if not isinstance(node, ast.Call):
        return None

    method = ast.unparse(node.func)
    if "." in method:
        method = method.split(".")[-1]
    if name_style == "camelCase":
        method = to_camel_case(method)
    elif name_style != "snake_case":
        raise ValueError(f"unsupported name style: {name_style}")

    arguments: List[str] = []
    for index, arg in enumerate(node.args):
        override = (literal_overrides or {}).get(index)
        if override is not None:
            try:
                arguments.append(python_literal_to_java(override, style=style))
                continue
            except ValueError:
                pass
        try:
            value = ast.literal_eval(arg)
        except (ValueError, SyntaxError):
            # Not a literal: pass the expression through as-is.
            try:
                arguments.append(ast.unparse(arg))
            except Exception:
                return None
            continue
        try:
            arguments.append(python_literal_to_java(value, style=style))
        except ValueError:
            return None

    for keyword in node.keywords:
        return None  # keyword arguments have no faithful Java analogue

    return f"{solution_var}.{method}({', '.join(arguments)})"


def build_java_test_cases(
    python_source: str,
    assertions: Sequence[str],
    styles: Sequence[str] = SUPPORTED_STYLES,
    evaluate: bool = True,
    timeout: float = 20.0,
    name_styles: Sequence[str] = SUPPORTED_NAME_STYLES,
) -> List[List[Dict]]:
    """
    Translate Python assertions into one Java test-case list per argument style.

    Args:
        python_source: Reference Python implementation.
        assertions: Python assertion statements.
        styles: Argument styles to emit.
        evaluate: Execute the reference program to obtain concrete expected
            values (recommended; falls back to static rewriting when the
            reference program cannot be executed).
        timeout: Reference-execution timeout.
        name_styles: Method-name conventions to emit.

    Returns:
        A list of variants; each variant is a list of test-case dictionaries
        accepted by :func:`semtrans.utils.java_runner.run_java_tests`.
    """
    parsed = [p for p in (parse_python_assert(a) for a in assertions) if p]
    if not parsed:
        return []

    expected_values: List[Any] = [None] * len(parsed)
    has_expected: List[bool] = [False] * len(parsed)
    if evaluate:
        expressions = [_expected_expression(p) for p in parsed]
        reference = evaluate_reference_outputs(python_source, expressions, timeout=timeout)
        for index, entry in enumerate(reference.get("results", [])[: len(parsed)]):
            if entry.get("ok"):
                expected_values[index] = _read_literal(entry.get("value", ""))
                has_expected[index] = True

    variants: List[List[Dict]] = []
    combinations = [(style, name_style) for style in styles for name_style in name_styles]
    for style, name_style in combinations:
        cases: List[Dict] = []
        ok = True
        for index, item in enumerate(parsed):
            call = _call_to_java(item.call, style, name_style=name_style)
            if call is None:
                ok = False
                break
            if has_expected[index]:
                try:
                    expected = python_literal_to_java(expected_values[index], style="list")
                except ValueError:
                    # An unrepresentable expected value invalidates this variant;
                    # the task is skipped rather than tested against a guess.
                    ok = False
                    break
            else:
                expected = _static_expected_literal(_expected_expression(item))
            if expected is None:
                ok = False
                break
            cases.append(
                {
                    "name": f"t{index}",
                    "call": call,
                    "expected": expected,
                    "python_assert": item.source,
                }
            )
        if ok and cases:
            variants.append(cases)
    return variants


def _expected_expression(item: ParsedAssert) -> str:
    """
    Return the Python expression whose value the Java test should compare against.

    ``assert f(x)`` becomes ``True``, ``assert not f(x)`` becomes ``False`` and
    ``assert f(x) == value`` becomes ``value``.
    """
    if item.expected_expr is None:
        return "True"
    return item.expected_expr


def _static_expected_literal(expression: str) -> Optional[str]:
    """Translate a literal expected-value expression without executing code."""
    try:
        value = ast.literal_eval(expression)
    except (ValueError, SyntaxError):
        return None
    try:
        return python_literal_to_java(value)
    except ValueError:
        return None


def validate_python_tests(
    python_source: str,
    assertions: Sequence[str],
    timeout: float = 20.0,
) -> bool:
    """
    Check that the reference implementation really satisfies its assertions.

    This guards against broken harnesses in the task pool: a test that the
    reference program fails cannot serve as supervision.

    Args:
        python_source: Reference implementation.
        assertions: Assertion statements.
        timeout: Subprocess timeout.

    Returns:
        True when every assertion passes against the reference program.
    """
    conditions: List[str] = []
    for assertion in assertions:
        text = assertion.strip()
        if not text.startswith("assert"):
            return False
        condition = text[len("assert"):].strip()
        try:
            ast.parse(condition, mode="eval")
        except SyntaxError:
            return False
        conditions.append(f"bool({condition})")
    if not conditions:
        return False

    reference = evaluate_reference_outputs(python_source, conditions, timeout=timeout)
    results = reference.get("results", [])
    if len(results) != len(conditions):
        return False
    return all(entry.get("ok") and entry.get("value") == "True" for entry in results)
