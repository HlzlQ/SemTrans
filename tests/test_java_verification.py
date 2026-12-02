"""
Tests for the Java verification chain.

The key property under test is that verification is *two-sided*: a correct
translation passes, and every kind of wrong translation (wrong logic, compile
error, crash, timeout, missing tests) is rejected with the right error category.
"""

from __future__ import annotations

import pytest

from semtrans.utils.java_runner import (
    COMPILATION_ERROR,
    INVALID_OUTPUT,
    RUNTIME_ERROR,
    SUCCESS,
    TEST_FAILURE,
    TIMEOUT_ERROR,
    java_available,
    prepare_solution_source,
    run_java_main_test,
    run_java_tests,
)

pytestmark = pytest.mark.skipif(
    not java_available(), reason="javac/java are required for verification tests"
)

ADD_CASES = [
    {"name": "t0", "call": "s.add(1, 2)", "expected": "3"},
    {"name": "t1", "call": "s.add(-5, 5)", "expected": "0"},
    {"name": "t2", "call": "s.add(1000000, 234567)", "expected": "1234567"},
]

GOOD_ADD = """
class Solution {
    public int add(int a, int b) { return a + b; }
}
"""

WRONG_ADD = """
class Solution {
    public int add(int a, int b) { return a - b; }
}
"""


def test_correct_translation_passes():
    result = run_java_tests(GOOD_ADD, ADD_CASES)
    assert result.success, result.short_message()
    assert result.error_type == SUCCESS


def test_wrong_translation_fails_with_test_failure():
    result = run_java_tests(WRONG_ADD, ADD_CASES)
    assert not result.success
    assert result.error_type == TEST_FAILURE
    assert result.failing_test == "t0"
    assert "expected=3" in result.stdout


def test_syntax_error_is_a_compilation_error():
    broken = "class Solution { public int add(int a, int b) { return a + } }"
    result = run_java_tests(broken, ADD_CASES)
    assert not result.success
    assert result.error_type == COMPILATION_ERROR
    assert "error" in result.compile_output.lower()


def test_runtime_exception_is_a_runtime_error():
    crashing = """
class Solution {
    public int add(int a, int b) { return a / (b - 2); }
}
"""
    result = run_java_tests(crashing, ADD_CASES)
    assert not result.success
    assert result.error_type == RUNTIME_ERROR


def test_infinite_loop_times_out():
    looping = """
class Solution {
    public int add(int a, int b) { while (true) { } }
}
"""
    result = run_java_tests(looping, ADD_CASES, run_timeout=3)
    assert not result.success
    assert result.error_type == TIMEOUT_ERROR


def test_empty_test_list_never_passes():
    result = run_java_tests(GOOD_ADD, [])
    assert not result.success
    assert result.error_type == INVALID_OUTPUT


def test_float_and_array_comparisons_use_tolerance_and_structure():
    cases = [
        {"call": "s.avg(new int[]{1, 2, 3, 4})", "expected": "2.5"},
        {"call": "s.sorted(new int[]{3, 1, 2})", "expected": "new int[]{1, 2, 3}"},
    ]
    code = """
class Solution {
    public double avg(int[] a) { double s = 0; for (int v : a) s += v; return s / a.length; }
    public int[] sorted(int[] a) { int[] b = a.clone(); java.util.Arrays.sort(b); return b; }
}
"""
    assert run_java_tests(code, cases).success

    # A tolerance-sized perturbation (1e-9) must still pass ...
    tolerant = [
        {"call": "s.half(3)", "expected": "1.5"},
    ]
    tolerant_code = "class Solution { public double half(int x) { return x / 2.0 + 1e-12; } }"
    assert run_java_tests(tolerant_code, tolerant).success

    # ... while a real difference must fail.
    intolerant_code = "class Solution { public double half(int x) { return x / 2.0 + 0.1; } }"
    assert not run_java_tests(intolerant_code, tolerant).success


def test_list_comparison_is_order_sensitive():
    cases = [{"call": "s.order(new int[]{3, 1, 2})", "expected": "new ArrayList<>(Arrays.asList(1, 2, 3))"}]
    good = """
class Solution {
    public java.util.List<Integer> order(int[] a) {
        java.util.List<Integer> out = new java.util.ArrayList<>();
        for (int v : a) out.add(v);
        java.util.Collections.sort(out);
        return out;
    }
}
"""
    bad = good.replace("java.util.Collections.sort(out);", "")
    assert run_java_tests(good, cases).success
    assert not run_java_tests(bad, cases).success


def test_multiple_assertions_all_must_pass():
    cases = [
        {"name": "a", "call": "s.sign(5)", "expected": "1"},
        {"name": "b", "call": "s.sign(-5)", "expected": "-1"},
        {"name": "c", "call": "s.sign(0)", "expected": "0"},
    ]
    partial = "class Solution { public int sign(int x) { return x > 0 ? 1 : -1; } }"
    result = run_java_tests(partial, cases)
    assert not result.success
    assert result.failing_test == "c"


def test_stdout_comparison():
    cases = [{"name": "print", "call": 's.greet("Ann")', "stdout": "Hello, Ann!"}]
    good = 'class Solution { public void greet(String n) { System.out.println("Hello, " + n + "!"); } }'
    bad = 'class Solution { public void greet(String n) { System.out.println("Hi " + n); } }'
    assert run_java_tests(good, cases).success
    assert not run_java_tests(bad, cases).success


def test_unfenced_output_is_extracted():
    fenced = "Here is the code:\n```java\nclass Solution { public int add(int a,int b){return a+b;} }\n```"
    assert run_java_tests(fenced, ADD_CASES).success

    unfenced = "Step 3: Code\nclass Solution { public int add(int a,int b){return a+b;} }"
    assert run_java_tests(unfenced, ADD_CASES).success


def test_bare_method_body_is_wrapped():
    body = "public int add(int a, int b) { return a + b; }"
    result = run_java_tests(body, ADD_CASES)
    assert result.success, result.short_message()


def test_humaneval_style_main_harness():
    solution = """
class Solution {
    public boolean isEven(int x) { return x % 2 == 0; }
}
"""
    harness = """
public class Main {
    public static void main(String[] args) {
        Solution s = new Solution();
        if (!s.isEven(4) || s.isEven(3)) { throw new AssertionError(); }
    }
}
"""
    assert run_java_main_test(solution, harness).success

    wrong = solution.replace("x % 2 == 0", "x % 2 == 1")
    failed = run_java_main_test(wrong, harness)
    assert not failed.success
    assert failed.error_type == TEST_FAILURE


def test_prepare_solution_source_wraps_and_repairs_braces():
    name, source = prepare_solution_source("class Solution { int f() { return 1; }")
    assert name == "Solution"
    assert source.count("{") == source.count("}")

    name, source = prepare_solution_source("int f() { return 1; }")
    assert name == "Solution"
    assert "class Solution" in source


def test_compile_sources_tolerates_lone_surrogates(tmp_path):
    """Sampled model output can contain unpaired surrogates (2026-11-05 crash)."""
    from semtrans.utils.java_runner import compile_sources, _sanitize_unicode

    bad = "class Foo { String s = \"\ud800\"; }"
    assert "\ud800" not in _sanitize_unicode(bad)
    _sanitize_unicode(bad).encode("utf-8")  # must be writable as UTF-8
    # The call must not raise; the sanitized file ("?" in a string literal)
    # is valid Java and compiles.
    ok, _, error = compile_sources({"Foo.java": bad}, str(tmp_path))
    assert ok, error
