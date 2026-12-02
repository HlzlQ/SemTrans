"""Tests for JavaX extraction, Java-derived oracles and Python verification."""

import pytest

from semtrans.utils.java2python_tests import (
    execute_java_oracle,
    extract_javax_source,
    javax_target_name,
    render_python_test_harness,
    validate_java_python_test_spec,
)
from semtrans.utils.java_runner import java_available
from semtrans.utils.python_runner import run_python_tests


JAVA_ADD = """
public class Solution {
    // SEMCODER_TARGET: add
    public static int add(int a, int b) { return a + b; }
}
"""


def _add_spec():
    return {
        "java_function_name": "add",
        "python_function_name": "add",
        "python_interface": "Solution.add(a: int, b: int) -> int",
        "parameters": [
            {"name": "a", "python_type": "int"},
            {"name": "b", "python_type": "int"},
        ],
        "tests": [
            {"java_arguments": ["2", "3"], "python_arguments": [2, 3]},
            {"java_arguments": ["-2", "-5"], "python_arguments": [-2, -5]},
        ],
        "reference_python": (
            "class Solution:\n"
            "    def add(self, a: int, b: int) -> int:\n"
            "        return a + b\n"
        ),
    }


def test_extracts_all_javax_record_variants():
    nl = {"id": "n", "nl": "implement", "fwd_mnl": "", "bwd_mnl": "", "response": f"```java\n{JAVA_ADD}\n```"}
    fwd = {"id": "f", "nl": "", "fwd_mnl": f"[JAVA]\n{JAVA_ADD}\n// call: x\n[/JAVA]", "bwd_mnl": "", "response": "trace"}
    bwd = {"id": "b", "nl": "", "fwd_mnl": "", "bwd_mnl": f"[JAVA]\n{JAVA_ADD}\n[/JAVA]", "response": "trace"}
    for record, expected_type in ((nl, "nl"), (fwd, "fwd_mnl"), (bwd, "bwd_mnl")):
        task_type, source = extract_javax_source(record)
        assert task_type == expected_type
        assert javax_target_name(source) == "add"
        assert "public static int add" in source


def test_spec_preserves_target_and_validates_arguments():
    spec = _add_spec()
    validate_java_python_test_spec(spec, "add")
    spec["tests"][0]["python_arguments"] = [2]
    with pytest.raises(ValueError, match="argument count"):
        validate_java_python_test_spec(spec, "add")


@pytest.mark.skipif(not java_available(), reason="JDK is not installed")
def test_java_execution_supplies_expected_values_and_validates_python():
    spec = _add_spec()
    validate_java_python_test_spec(spec, "add")
    expected, java_validation = execute_java_oracle(JAVA_ADD, spec)
    assert expected == [5, -7]
    assert java_validation["success"]
    harness = render_python_test_harness(spec, expected)
    passed = run_python_tests(spec["reference_python"], harness)
    assert passed.success, passed.stderr
    wrong = run_python_tests(
        "class Solution:\n    def add(self, a, b):\n        return a - b\n",
        harness,
    )
    assert not wrong.success
    assert wrong.error_type == "test_failure"


def test_missing_target_is_rejected():
    with pytest.raises(ValueError, match="SEMCODER_TARGET"):
        javax_target_name("class Solution { public static int add(int a, int b) { return a + b; } }")
