"""
Tests for the Stage III task pool and the evaluation metrics.

Real D2 records are used so the Python->Java test translation is exercised
against the corpus it will actually see, and every generated harness is
verified with real ``javac``/``java`` where a reference translation exists.
"""

from __future__ import annotations

import json
import math
import os

import pytest

from semtrans.utils.evaluation import (
    compute_pass_at_k,
    evaluate_translation,
    pass_at_1,
    verify_java_prediction,
)
from semtrans.utils.java_runner import java_available
from semtrans.utils.py2java_tests import (
    build_java_test_cases,
    parse_python_assert,
    python_literal_to_java,
    validate_python_tests,
)
from semtrans.utils.task_pool import (
    build_task_pool,
    convert_python_test_harness,
    load_d2_records,
    split_task_pool,
)

D2_PATH = os.environ.get(
    "SEMTRANS_D2_PATH",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "D2.jsonl")),
)


def _d2_available() -> bool:
    return os.path.exists(D2_PATH)


def test_parse_python_assert_forms():
    parsed = parse_python_assert('assert f([1, 2], "a") == [3]')
    assert parsed is not None
    assert parsed.call == "f([1, 2], 'a')"
    assert parsed.expected_expr == "[3]"

    truthy = parse_python_assert("assert f(2)")
    assert truthy is not None and truthy.expected_expr == "True"

    negated = parse_python_assert("assert not f(-1)")
    assert negated is not None

    assert parse_python_assert("x = 1") is None
    assert parse_python_assert("assert a < b < c") is None


def test_python_literal_to_java_covers_scalars_and_containers():
    assert python_literal_to_java(3) == "3"
    assert python_literal_to_java(True) == "true"
    assert python_literal_to_java(None) == "null"
    assert python_literal_to_java(2.5) == "2.5"
    assert python_literal_to_java("a\"b") == '"a\\"b"'
    assert python_literal_to_java([1, 2]) == "new ArrayList<>(Arrays.asList(1, 2))"
    assert python_literal_to_java([[1], [2]]) == (
        "new ArrayList<>(Arrays.asList(new ArrayList<>(Arrays.asList(1)), "
        "new ArrayList<>(Arrays.asList(2))))"
    )
    assert python_literal_to_java([1, 2], style="array") == "new int[]{1, 2}"


def test_validate_python_tests_accepts_and_rejects():
    good = "def f(x):\n    return x + 1\n"
    assert validate_python_tests(good, ["assert f(1) == 2"])
    assert not validate_python_tests(good, ["assert f(1) == 3"])
    assert not validate_python_tests("def f(:\n", ["assert f(1)"])


def test_build_java_test_cases_emits_style_variants():
    source = "def total(xs):\n    return sum(xs)\n"
    variants = build_java_test_cases(source, ["assert total([1, 2, 3]) == 6"])
    assert len(variants) >= 2
    calls = {variant[0]["call"] for variant in variants}
    assert any("ArrayList" in call for call in calls)
    assert any("new int[]" in call for call in calls)
    for variant in variants:
        assert variant[0]["expected"] == "6"


@pytest.mark.skipif(not _d2_available(), reason="D2 corpus not available")
def test_task_pool_from_real_d2_records():
    records = load_d2_records(D2_PATH, limit=5)
    assert records and "python_code" in records[0]

    tasks, stats = build_task_pool(records)
    assert stats.usable == len(tasks) > 0
    for task in tasks:
        assert task["source_code"].strip()
        assert task["variants"], "each task needs at least one harness variant"
        assert all(case.get("call") for case in task["variants"][0])
        assert all(case.get("expected") is not None for case in task["variants"][0])


@pytest.mark.skipif(not _d2_available(), reason="D2 corpus not available")
def test_convert_python_test_harness_handles_both_shapes():
    as_list = convert_python_test_harness(["assert f(1) == 2", "assert g() == 3"])
    assert as_list == ["assert f(1) == 2", "assert g() == 3"]

    as_text = convert_python_test_harness("assert f(1) == 2\nassert g() == 3")
    assert as_text == ["assert f(1) == 2", "assert g() == 3"]


@pytest.mark.skipif(
    not (java_available() and _d2_available()), reason="javac and D2 are required"
)
def test_real_task_is_rejected_for_wrong_java():
    records = load_d2_records(D2_PATH, limit=3)
    tasks, _ = build_task_pool(records)
    wrong = "class Solution { public Object nothing(Object... a) { return null; } }"
    for task in tasks:
        assert not verify_java_prediction(wrong, task).success


@pytest.mark.skipif(
    not (java_available() and _d2_available()), reason="javac and D2 are required"
)
def test_real_task_accepts_a_correct_translation():
    task = {
        "id": "synthetic",
        "source_code": "def filter_strings_by_prefix(l, p):\n    return [s for s in l if s.startswith(p)]\n",
        "variants": build_java_test_cases(
            "def filter_strings_by_prefix(l, p):\n    return [s for s in l if s.startswith(p)]\n",
            ['assert filter_strings_by_prefix(["apple", "apricot", "kiwi"], "ap") == ["apple", "apricot"]'],
        ),
    }
    good = """
class Solution {
    public java.util.List<String> filter_strings_by_prefix(java.util.List<String> l, String p) {
        java.util.List<String> out = new java.util.ArrayList<>();
        for (String s : l) if (s.startsWith(p)) out.add(s);
        return out;
    }
}
"""
    result = verify_java_prediction(good, task)
    assert result.success, result.short_message()


def test_compute_pass_at_k_matches_the_estimator():
    # pass@1 is just the empirical success rate.
    assert compute_pass_at_k(10, 3, 1) == pytest.approx(0.3)
    # The unbiased estimator for k > 1 is 1 - C(n-c, k)/C(n, k).
    expected = 1 - math.comb(7, 2) / math.comb(10, 2)
    assert compute_pass_at_k(10, 3, 2) == pytest.approx(expected)
    assert compute_pass_at_k(5, 5, 2) == 1.0
    assert compute_pass_at_k(5, 0, 2) == 0.0
    with pytest.raises(ValueError):
        compute_pass_at_k(5, 0, 0)


def test_pass_at_1_handles_empty_input():
    assert pass_at_1([]) == 0.0
    assert pass_at_1([True, False, True, True]) == 0.75


@pytest.mark.skipif(not java_available(), reason="javac is required")
def test_evaluate_translation_reports_real_numbers():
    tasks = [
        {
            "id": "add",
            "variants": [[{"name": "t0", "call": "s.add(1, 2)", "expected": "3"}]],
        },
        {
            "id": "mul",
            "variants": [[{"name": "t0", "call": "s.mul(2, 3)", "expected": "6"}]],
        },
    ]
    predictions = [
        "class Solution { public int add(int a, int b) { return a + b; } }",
        "class Solution { public int mul(int a, int b) { return a + b; } }",
    ]
    metrics = evaluate_translation(predictions, tasks)
    assert metrics["total"] == 2
    assert metrics["passed"] == 1
    assert metrics["ca@1"] == pytest.approx(0.5)
    assert metrics["error_distribution"]["success"] == 1
    assert metrics["error_distribution"]["test_failure"] == 1
    assert [row["passed"] for row in metrics["per_task"]] == [True, False]


def test_evaluate_translation_rejects_length_mismatch():
    with pytest.raises(ValueError):
        evaluate_translation(["code"], [])


def test_split_task_pool_is_seeded_disjoint_and_reserves_holdout():
    tasks = [{"id": f"task-{i}"} for i in range(12)]
    train, heldout = split_task_pool(tasks, heldout_size=3, train_size=5, seed=17)
    repeated = split_task_pool(tasks, heldout_size=3, train_size=5, seed=17)
    assert [task["id"] for task in train] == [task["id"] for task in repeated[0]]
    assert [task["id"] for task in heldout] == [task["id"] for task in repeated[1]]
    assert len(train) == 5 and len(heldout) == 3
    assert {task["id"] for task in train}.isdisjoint(task["id"] for task in heldout)


def test_split_task_pool_rejects_insufficient_or_duplicate_tasks():
    with pytest.raises(ValueError):
        split_task_pool([{"id": "a"}, {"id": "b"}], heldout_size=2)
    with pytest.raises(ValueError):
        split_task_pool([{"id": "a"}, {"id": "a"}, {"id": "b"}], heldout_size=1)


@pytest.mark.skipif(not _d2_available(), reason="D2 corpus not available")
def test_task_pool_cache_round_trip(tmp_path):
    from semtrans.utils.task_pool import load_or_build_task_pool

    records = load_d2_records(D2_PATH, limit=5)
    cache = tmp_path / "pool.json"
    tasks, stats = load_or_build_task_pool(records, cache_path=str(cache))
    assert cache.exists()

    # Second call must load the identical pool without rebuilding.
    tasks2, stats2 = load_or_build_task_pool(records, cache_path=str(cache))
    assert tasks2 == tasks
    assert stats2.as_dict() == stats.as_dict()


def test_task_pool_cache_rejects_record_count_mismatch(tmp_path):
    from semtrans.utils.task_pool import load_or_build_task_pool

    cache = tmp_path / "pool.json"
    cache.write_text(
        json.dumps(
            {
                "stats": {"total_records": 999},
                "tasks": [{"id": "x", "source_code": "def f(): pass"}],
            }
        ),
        encoding="utf-8",
    )
    calls = []

    def fake_build(records, **kwargs):
        calls.append(len(records))
        return [], None

    import semtrans.utils.task_pool as task_pool_module

    original = task_pool_module.build_task_pool
    task_pool_module.build_task_pool = fake_build
    try:
        load_or_build_task_pool([{"a": 1}], cache_path=str(cache))
    finally:
        task_pool_module.build_task_pool = original
    assert calls == [1]
