"""
Tests for prompt templates and the structured-reasoning parser.

The central invariant: whatever :func:`format_reasoning_target` emits for Stage
III supervision must be exactly what the Stage II parser consumes.  If those two
drift apart, training silently teaches the model a format inference cannot read.
"""

from __future__ import annotations

import pytest

from semtrans.prompts import (
    STEP1_HEADER,
    STEP2_HEADER,
    STEP3_HEADER,
    format_reasoning_target,
    build_reconstruction_prompt,
    build_repair_prompt,
    build_translation_prompt,
    format_stage1_prompt,
)
from semtrans.stages.stage2_reasoning import (
    is_complete_reasoning,
    parse_structured_output,
)

R_EXEC = "The program adds two integers and returns their sum."
R_PLAN = "Map to `int add(int a, int b)`, returning a + b."
JAVA = "class Solution {\n    public int add(int a, int b) { return a + b; }\n}"


def test_target_round_trips_through_the_parser():
    target = format_reasoning_target(R_EXEC, R_PLAN, JAVA)
    parsed = parse_structured_output(target)

    assert is_complete_reasoning(parsed)
    assert R_EXEC in parsed["r_exec"]
    assert R_PLAN in parsed["r_plan"]
    assert parsed["target_code"] == JAVA


def test_target_contains_all_three_step_headers():
    target = format_reasoning_target(R_EXEC, R_PLAN, JAVA)
    for header in (STEP1_HEADER, STEP2_HEADER, STEP3_HEADER):
        assert header in target
    assert "```java" in target and target.rstrip().endswith("```")


def test_parser_tolerates_markdown_and_chat_markers():
    noisy = (
        "<|im_start|>assistant\n"
        "### Step 1 - Execution Semantics\n"
        "Body one.\n\n"
        "### Step 2 - Translation Planning\n"
        "Body two.\n\n"
        "### Step 3 - Java Code\n"
        "```java\nclass Solution { int f() { return 1; } }\n```\n"
        "<|im_end|>"
    )
    parsed = parse_structured_output(noisy)
    assert "Body one." in parsed["r_exec"]
    assert "Body two." in parsed["r_plan"]
    assert parsed["target_code"].startswith("class Solution")


def test_parser_does_not_split_on_inline_step_references():
    text = (
        "Step 1 - Execution Semantics Understanding (R_exec)\n"
        "In step 1 of the loop the variable is initialised, then step 2 mutates it.\n\n"
        "Step 2 - Translation Planning (R_plan)\n"
        "Use an int.\n\n"
        "Step 3 - Java Code\n"
        "```java\nclass Solution { int f() { return 1; } }\n```"
    )
    parsed = parse_structured_output(text)
    assert "step 2 mutates it" in parsed["r_exec"]
    assert "Use an int." in parsed["r_plan"]


def test_parser_handles_missing_fence_and_missing_steps():
    no_fence = "Step 1: a\nStep 2: b\nStep 3: class Solution { int f(){return 1;} }"
    parsed = parse_structured_output(no_fence)
    assert parsed["target_code"].startswith("class Solution")

    no_steps = "Here is the Java:\n```java\nclass Solution { int f(){return 1;} }\n```"
    parsed = parse_structured_output(no_steps)
    assert parsed["target_code"].startswith("class Solution")
    assert not is_complete_reasoning(parsed)


def test_parser_reports_incompleteness_for_truncated_output():
    truncated = format_reasoning_target(R_EXEC, R_PLAN, "")[: len(R_EXEC) + 80]
    assert not is_complete_reasoning(parse_structured_output(truncated))


def test_translation_prompt_keeps_literal_braces():
    prompt = build_translation_prompt("def f():\n    return {1: 2}")
    assert "def f():" in prompt
    assert "{1: 2}" in prompt
    assert "{source_code}" not in prompt


def test_repair_and_reconstruction_prompts_embed_inputs():
    repair = build_repair_prompt("def f(): pass", "class Solution {}", "error: missing return")
    assert "def f():" in repair and "class Solution {}" in repair
    assert "missing return" in repair

    reconstruction = build_reconstruction_prompt("def f(): pass", "class Solution {}")
    assert "def f():" in reconstruction and "class Solution {}" in reconstruction


@pytest.mark.parametrize(
    "task_type,needle",
    [
        ("intent", "[Solution]"),
        ("forward", "[MONOLOGUE]"),
        ("backward", "[MONOLOGUE]"),
    ],
)
def test_stage1_prompts_open_the_expected_block(task_type, needle):
    prompt = format_stage1_prompt(task_type, "INSTRUCTION BODY")
    assert "INSTRUCTION BODY" in prompt
    assert prompt.rstrip().endswith(needle) or needle in prompt


def test_unknown_stage1_task_type_raises():
    with pytest.raises(ValueError):
        format_stage1_prompt("nonsense", "x")
