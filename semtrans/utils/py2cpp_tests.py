"""Build validated C++ test specifications for D2 Python assertions."""

from __future__ import annotations

import ast
import json
from typing import Any, Dict, List, Sequence

from semtrans.utils.py2java_tests import evaluate_reference_outputs, parse_python_assert


def _literal_value(entry: Dict[str, Any]) -> Any:
    if not entry.get("ok"):
        raise ValueError(entry.get("error", "reference expression failed"))
    try:
        value = ast.literal_eval(entry.get("value", ""))
    except (ValueError, SyntaxError) as exc:
        raise ValueError("reference value is not a supported literal") from exc
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("reference value is not JSON-serialisable") from exc
    return value


def extract_reference_cases(python_source: str, assertions: Sequence[str]) -> Dict[str, Any]:
    """Evaluate assertion arguments and expected values against the Python reference."""
    parsed = [parse_python_assert(item) for item in assertions]
    if not parsed or any(item is None for item in parsed):
        raise ValueError("one or more Python assertions are unsupported")
    parsed = [item for item in parsed if item is not None]

    expressions: List[str] = []
    layouts: List[Dict[str, int]] = []
    function_name = ""
    for item in parsed:
        if item.negated:
            raise ValueError("negated comparisons are not supported")
        call = ast.parse(item.call, mode="eval").body
        if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.keywords:
            raise ValueError("only direct calls with positional arguments are supported")
        if function_name and call.func.id != function_name:
            raise ValueError("an assertion set calls multiple functions")
        function_name = call.func.id
        expected = item.expected_expr or "True"
        layouts.append({"arguments": len(call.args), "expected": 1})
        expressions.extend(ast.unparse(argument) for argument in call.args)
        expressions.append(expected)

    reference = evaluate_reference_outputs(python_source, expressions)
    results = reference.get("results", [])
    if len(results) != len(expressions):
        raise ValueError(reference.get("error", "reference execution returned incomplete results"))
    cases = []
    offset = 0
    for index, (item, layout) in enumerate(zip(parsed, layouts)):
        count = layout["arguments"]
        arguments = []
        for entry in results[offset:offset + count]:
            arguments.append({"value": _literal_value(entry), "python_type": entry.get("type", "")})
        offset += count
        expected_entry = results[offset]
        offset += 1
        cases.append({
            "name": f"t{index}",
            "python_assert": item.source,
            "arguments": arguments,
            "expected": {
                "value": _literal_value(expected_entry),
                "python_type": expected_entry.get("type", ""),
            },
        })
    return {"function_name": function_name, "cases": cases}


def validate_cpp_test_spec(spec: Dict[str, Any], reference: Dict[str, Any]) -> None:
    """Validate the GLM response schema and its alignment with reference tests."""
    if not isinstance(spec, dict):
        raise ValueError("GLM response must be a JSON object")
    required = ("function_name", "cpp_interface", "return_type", "parameters", "tests", "reference_cpp")
    missing = [key for key in required if key not in spec]
    if missing:
        raise ValueError("missing fields: " + ", ".join(missing))
    if spec["function_name"] != reference["function_name"]:
        raise ValueError("C++ function name differs from the Python reference")
    if not str(spec["cpp_interface"]).strip() or reference["function_name"] not in str(spec["cpp_interface"]):
        raise ValueError("cpp_interface is empty or does not name the required function")
    if str(spec["return_type"]).strip() in ("", "void"):
        raise ValueError("only non-void return-value tests are supported")
    parameters = spec["parameters"]
    tests = spec["tests"]
    if not isinstance(parameters, list) or not parameters:
        raise ValueError("parameters must be a non-empty list")
    if not isinstance(tests, list) or len(tests) != len(reference["cases"]):
        raise ValueError("GLM must return exactly one C++ test per Python assertion")
    for parameter in parameters:
        if not isinstance(parameter, dict) or not parameter.get("name") or not parameter.get("cpp_type"):
            raise ValueError("each parameter needs name and cpp_type")
    if "class Solution" not in str(spec["reference_cpp"]):
        raise ValueError("reference_cpp must contain class Solution")

    for index, (test, reference_case) in enumerate(zip(tests, reference["cases"])):
        if not isinstance(test, dict):
            raise ValueError("each test must be an object")
        arguments = test.get("arguments")
        if not isinstance(arguments, list) or len(arguments) != len(parameters):
            raise ValueError(f"test {index} has the wrong argument count")
        if len(arguments) != len(reference_case["arguments"]):
            raise ValueError(f"test {index} differs from the reference argument count")
        if not all(str(argument).strip() for argument in arguments):
            raise ValueError(f"test {index} contains an empty argument")
        if not str(test.get("expected", "")).strip():
            raise ValueError(f"test {index} has an empty expected expression")
        if test.get("comparison", "exact") not in ("exact", "tolerance"):
            raise ValueError(f"test {index} has an unsupported comparison")


def render_cpp_test_harness(spec: Dict[str, Any]) -> str:
    """Render a standalone C++17 main harness from a validated test specification."""
    lines = [
        "#include <bits/stdc++.h>",
        "using namespace std;",
        "",
        "static bool semtrans_close(double actual, double expected) {",
        "    if (std::isnan(actual) || std::isnan(expected)) return std::isnan(actual) && std::isnan(expected);",
        "    if (std::isinf(actual) || std::isinf(expected)) return actual == expected;",
        "    return std::abs(actual - expected) <= 1e-6 * std::max({1.0, std::abs(actual), std::abs(expected)});",
        "}",
        "",
        "int main() {",
        "    Solution solution;",
        "    try {",
    ]
    function_name = spec["function_name"]
    for index, test in enumerate(spec["tests"]):
        arguments = ", ".join(str(item) for item in test["arguments"])
        comparison = test.get("comparison", "exact")
        predicate = (
            f"semtrans_close(static_cast<double>(actual_{index}), static_cast<double>(expected_{index}))"
            if comparison == "tolerance"
            else f"actual_{index} == expected_{index}"
        )
        lines.extend([
            f"        auto actual_{index} = solution.{function_name}({arguments});",
            f"        auto expected_{index} = {test['expected']};",
            f"        if (!({predicate})) {{",
            f"            cerr << \"Test {index} failed\" << endl;",
            "            return 1;",
            "        }",
        ])
    lines.extend([
        "    } catch (const exception &error) {",
        "        cerr << \"Unhandled exception: \" << error.what() << endl;",
        "        return 2;",
        "    } catch (...) {",
        "        cerr << \"Unhandled non-standard exception\" << endl;",
        "        return 3;",
        "    }",
        "    cout << \"ALL_TESTS_PASSED\" << endl;",
        "    return 0;",
        "}",
    ])
    return "\n".join(lines) + "\n"
