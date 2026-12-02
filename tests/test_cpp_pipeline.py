"""Tests for D2 C++ harness construction, parsing, verification, and sharding."""

import json

import pytest

from semtrans.prompts import build_cpp_translation_prompt, format_cpp_reasoning_target
from semtrans.stages.stage2_reasoning import is_complete_reasoning, parse_structured_output
from semtrans.utils.cpp_runner import cpp_available, extract_cpp_code, run_cpp_tests
from semtrans.utils.py2cpp_tests import (
    extract_reference_cases,
    render_cpp_test_harness,
    validate_cpp_test_spec,
)
from scripts.translate_d2_cpp import _sharded_path


def _add_spec():
    return {
        "function_name": "add",
        "cpp_interface": "int add(int a, int b)",
        "return_type": "int",
        "parameters": [
            {"name": "a", "cpp_type": "int"},
            {"name": "b", "cpp_type": "int"},
        ],
        "tests": [
            {"arguments": ["1", "2"], "expected": "3", "comparison": "exact"},
            {"arguments": ["-2", "5"], "expected": "3", "comparison": "exact"},
        ],
        "reference_cpp": (
            "#include <bits/stdc++.h>\n"
            "class Solution { public: int add(int a, int b) { return a + b; } };"
        ),
    }


def test_cpp_prompt_and_parser_round_trip():
    prompt = build_cpp_translation_prompt("def add(a, b): return a + b", "int add(int a, int b)")
    assert "C++17" in prompt
    assert "int add(int a, int b)" in prompt
    completion = format_cpp_reasoning_target("execute addition", "map ints", _add_spec()["reference_cpp"])
    parsed = parse_structured_output(completion, code_extractor=extract_cpp_code)
    assert is_complete_reasoning(parsed)
    assert parsed["r_exec"] == "execute addition"
    assert parsed["r_plan"] == "map ints"
    assert "return a + b" in parsed["target_code"]


def test_reference_cases_use_real_python_execution():
    reference = extract_reference_cases(
        "def add(a, b):\n    return a + b\n",
        ["assert add(1, 2) == 3", "assert add(-2, 5) == 3"],
    )
    assert reference["function_name"] == "add"
    assert [case["expected"]["value"] for case in reference["cases"]] == [3, 3]
    assert reference["cases"][0]["arguments"][0]["value"] == 1


def test_spec_requires_same_function_and_test_count():
    reference = extract_reference_cases("def add(a, b): return a + b", ["assert add(1, 2) == 3"])
    spec = _add_spec()
    spec["tests"] = spec["tests"][:1]
    validate_cpp_test_spec(spec, reference)
    spec["function_name"] = "other"
    with pytest.raises(ValueError, match="differs"):
        validate_cpp_test_spec(spec, reference)


@pytest.mark.skipif(not cpp_available(), reason="g++ is not installed")
def test_real_cpp_verification_accepts_correct_and_rejects_wrong():
    spec = _add_spec()
    harness = render_cpp_test_harness(spec)
    correct = run_cpp_tests(spec["reference_cpp"], harness)
    wrong = run_cpp_tests(
        "class Solution { public: int add(int a, int b) { return a - b; } };", harness
    )
    assert correct.success
    assert "ALL_TESTS_PASSED" in correct.stdout
    assert not wrong.success
    assert wrong.error_type == "test_failure"


@pytest.mark.skipif(not cpp_available(), reason="g++ is not installed")
def test_cpp_vector_equality_and_tolerance():
    source = "def values(xs):\n    return [x * 0.5 for x in xs]\n"
    reference = extract_reference_cases(source, ["assert values([1, 2]) == [0.5, 1.0]"])
    spec = {
        "function_name": "values",
        "cpp_interface": "std::vector<double> values(std::vector<int> xs)",
        "return_type": "std::vector<double>",
        "parameters": [{"name": "xs", "cpp_type": "std::vector<int>"}],
        "tests": [{
            "arguments": ["std::vector<int>{1, 2}"],
            "expected": "std::vector<double>{0.5, 1.0}",
            "comparison": "exact",
        }],
        "reference_cpp": (
            "#include <bits/stdc++.h>\n"
            "class Solution { public: std::vector<double> values(std::vector<int> xs) { "
            "std::vector<double> out; for (int x : xs) out.push_back(x * 0.5); return out; } };"
        ),
    }
    validate_cpp_test_spec(spec, reference)
    assert run_cpp_tests(spec["reference_cpp"], render_cpp_test_harness(spec)).success


def test_shard_paths_are_deterministic(tmp_path):
    path = tmp_path / "verified.jsonl"
    assert _sharded_path(path, 0, 1) == path
    assert _sharded_path(path, 2, 6).name == "verified.shard02.jsonl"
    payload = {"id": "task-1", "passed": True}
    _sharded_path(path, 2, 6).write_text(json.dumps(payload) + "\n", encoding="utf-8")
    assert json.loads(_sharded_path(path, 2, 6).read_text()) == payload


def test_glm_translation_uses_the_structured_prompt_and_parser():
    from types import SimpleNamespace
    from scripts.translate_d2_cpp_glm import _request_translation

    prompt = build_cpp_translation_prompt("def add(a, b): return a + b", "int add(int a, int b)")
    completion = format_cpp_reasoning_target("execute addition", "map ints", _add_spec()["reference_cpp"])

    class Messages:
        def create(self, **kwargs):
            assert kwargs["model"] == "glm-test"
            assert kwargs["temperature"] == 0.2
            assert kwargs["max_tokens"] == 1600
            assert kwargs["messages"] == [{"role": "user", "content": prompt}]
            return SimpleNamespace(content=[SimpleNamespace(type="text", text=completion)])

    client = SimpleNamespace(messages=Messages())
    parsed = _request_translation(client, "glm-test", prompt, 0.2, 1600)
    assert is_complete_reasoning(parsed)
    assert parsed["r_exec"] == "execute addition"
    assert parsed["r_plan"] == "map ints"
    assert "return a + b" in parsed["target_code"]
