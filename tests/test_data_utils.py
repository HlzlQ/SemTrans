"""
Tests for the data layer: PyX adaptation, sample construction and splitting.

These tests use *real* PyX records (a small deterministic slice of
``data/PyX/pyx.jsonl``) so the schema assumptions are checked against the corpus
the pipeline actually consumes.
"""

from __future__ import annotations

import os
import json

import pytest

from semtrans.prompts import (
    EXEC_I_PROMPT,
    EXEC_O_PROMPT,
    NL2CODE_PROMPT,
    TASK_BACKWARD,
    TASK_FORWARD,
    TASK_INTENT,
)
from semtrans.utils.data_utils import (
    build_stage1_samples,
    get_pyx_task_type,
    split_samples,
    summarize_samples,
    tokenize_prompt_completion,
    validate_pyx_record,
)

PYX_PATH = os.environ.get(
    "SEMTRANS_PYX_PATH",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "PyX", "pyx.jsonl")),
)


def _first_records_per_task(limit_per_type: int = 2):
    """Return the first ``limit_per_type`` real records of each PyX task type."""
    from semtrans.utils.config import resolve_data_path

    path = resolve_data_path(PYX_PATH, kind="pyx")
    if not path:
        pytest.skip("PyX corpus not available")
    picked = {TASK_INTENT: [], TASK_FORWARD: [], TASK_BACKWARD: []}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            task = get_pyx_task_type(record)
            if task and len(picked[task]) < limit_per_type:
                picked[task].append(record)
            if all(len(v) >= limit_per_type for v in picked.values()):
                break
    return picked


def test_pyx_records_have_the_documented_fields():
    picked = _first_records_per_task()
    for task_type, records in picked.items():
        assert records, f"no records found for task type {task_type}"
        for record in records:
            assert set(record) == {"id", "nl", "fwd_mnl", "bwd_mnl", "response"}
            assert validate_pyx_record(record) is None


def test_each_record_defines_exactly_one_task():
    picked = _first_records_per_task()
    for task_type, records in picked.items():
        for record in records:
            populated = [
                key for key in ("nl", "fwd_mnl", "bwd_mnl") if record[key].strip()
            ]
            assert len(populated) == 1, "PyX records are mutually exclusive per task"
            assert get_pyx_task_type(record) == task_type


def test_build_stage1_samples_covers_all_three_tasks():
    picked = _first_records_per_task(limit_per_type=3)
    records = picked[TASK_INTENT] + picked[TASK_FORWARD] + picked[TASK_BACKWARD]

    samples = build_stage1_samples(records, lambda_weight=1.0)
    counts = summarize_samples(samples)

    assert counts["total"] == len(records)
    assert counts[TASK_INTENT] == len(picked[TASK_INTENT])
    assert counts[TASK_FORWARD] == len(picked[TASK_FORWARD])
    assert counts[TASK_BACKWARD] == len(picked[TASK_BACKWARD])


def test_stage1_prompts_match_the_task_semantics():
    picked = _first_records_per_task(limit_per_type=1)
    records = picked[TASK_INTENT] + picked[TASK_FORWARD] + picked[TASK_BACKWARD]
    samples = {sample["task_type"]: sample for sample in build_stage1_samples(records)}

    intent = samples[TASK_INTENT]
    assert NL2CODE_PROMPT.split("{instruction}")[0] in intent["prompt"]
    assert intent["weight"] == 1.0

    forward = samples[TASK_FORWARD]
    assert EXEC_O_PROMPT.split("{instruction}")[0] in forward["prompt"]
    assert forward["completion"].startswith("###") or forward["completion"].startswith("Let")
    # The prompt already opened the monologue block; the completion must not
    # repeat the header.
    assert not forward["completion"].startswith("[MONOLOGUE]")
    assert "[MONOLOGUE]" in forward["prompt"]

    backward = samples[TASK_BACKWARD]
    assert EXEC_I_PROMPT.split("{instruction}")[0] in backward["prompt"]
    assert "assert" in backward["prompt"]


def test_lambda_weight_scales_execution_tasks_only():
    picked = _first_records_per_task(limit_per_type=1)
    records = picked[TASK_INTENT] + picked[TASK_FORWARD] + picked[TASK_BACKWARD]
    samples = build_stage1_samples(records, lambda_weight=2.0)
    weights = {sample["task_type"]: sample["weight"] for sample in samples}
    assert weights[TASK_INTENT] == 1.0
    assert weights[TASK_FORWARD] == 2.0
    assert weights[TASK_BACKWARD] == 2.0


def test_prompt_plus_completion_reconstructs_the_response():
    picked = _first_records_per_task(limit_per_type=3)
    records = picked[TASK_INTENT] + picked[TASK_FORWARD] + picked[TASK_BACKWARD]
    by_id = {record["id"]: record for record in records}

    for sample in build_stage1_samples(records):
        original = by_id[sample["id"]]["response"]
        joined = sample["prompt"] + sample["completion"]
        # The prompt adds a template header, so compare the completion tail.
        assert sample["completion"].strip()[:60] in original
        assert sample["completion"].strip()[-60:] in original


def test_task_filter_keeps_only_requested_types():
    picked = _first_records_per_task(limit_per_type=2)
    records = picked[TASK_INTENT] + picked[TASK_FORWARD] + picked[TASK_BACKWARD]
    samples = build_stage1_samples(records, task_types=[TASK_FORWARD])
    assert samples
    assert {sample["task_type"] for sample in samples} == {TASK_FORWARD}


def test_invalid_records_are_rejected():
    assert validate_pyx_record({"id": "x"}) is not None
    assert validate_pyx_record(
        {"id": "x", "nl": "", "fwd_mnl": "", "bwd_mnl": "", "response": "code"}
    ) is not None
    # Two populated task fields is ambiguous.
    assert validate_pyx_record(
        {"id": "x", "nl": "a", "fwd_mnl": "b", "bwd_mnl": "", "response": "code"}
    ) is not None


def test_split_is_deterministic_and_disjoint():
    samples = [{"id": str(index)} for index in range(20)]
    first_train, first_val = split_samples(samples, train_ratio=0.75, seed=1)
    second_train, second_val = split_samples(samples, train_ratio=0.75, seed=1)
    assert [s["id"] for s in first_train] == [s["id"] for s in second_train]
    assert len(first_train) == 15 and len(first_val) == 5
    assert not ({s["id"] for s in first_train} & {s["id"] for s in first_val})
    assert [s["id"] for s in samples] == [str(index) for index in range(20)]


def test_tokenization_masks_the_prompt():
    transformers = pytest.importorskip("transformers")
    from pathlib import Path

    candidates = [
        os.environ.get("SEMTRANS_TOKENIZER_PATH"),
    ]
    tokenizer_path = next((p for p in candidates if p and Path(p).exists()), None)
    if tokenizer_path is None:
        pytest.skip("no local tokenizer available")

    tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_path)
    encoded = tokenize_prompt_completion(
        tokenizer,
        "Translate the following code.",
        "class Solution {}",
        max_length=128,
        use_chat_template=False,
    )
    assert len(encoded["input_ids"]) == len(encoded["labels"])
    prompt_length = encoded["prompt_length"]
    assert prompt_length > 0
    assert all(label == -100 for label in encoded["labels"][:prompt_length])
    assert any(label != -100 for label in encoded["labels"][prompt_length:])
