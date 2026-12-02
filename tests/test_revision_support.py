"""
Tests for the revision-support tooling: seeding, token-matched ablation
controls, run-cost accounting, multi-seed aggregation, and the
false-acceptance audit (reviewer concerns #6, #7, #9, #10).
"""

from __future__ import annotations

import random

import pytest

from semtrans.prompts import build_cot_translation_prompt
from semtrans.stages.stage3_selftraining import IterationStats
from semtrans.stages.stage3_selftraining import SelfTraining
from scripts.aggregate_seeds import validate_run_group
from semtrans.utils.baselines import CoTTranslator, DirectTranslator
from semtrans.utils.data_utils import (
    match_token_budget,
    sample_token_counts,
    training_sequence_counts,
    whitespace_token_count,
)
from semtrans.utils.java_runner import extract_java_code
from semtrans.utils.seed_utils import set_global_seed
from semtrans.utils.stats_utils import (
    aggregate_metric,
    cohens_kappa,
    false_acceptance_rate,
    mean_std,
    select_audit_rows,
    summarize_counts,
)


def _sample(sample_id: str, prompt: str, completion: str) -> dict:
    return {"id": sample_id, "prompt": prompt, "completion": completion}


# ---------------------------------------------------------------------------
# Seeding
# ---------------------------------------------------------------------------

def test_set_global_seed_reproduces_python_random():
    set_global_seed(123)
    first = [random.random() for _ in range(3)]
    set_global_seed(123)
    assert [random.random() for _ in range(3)] == first


def test_set_global_seed_reproduces_torch_sampling():
    torch = pytest.importorskip("torch")
    set_global_seed(7)
    first = torch.rand(5)
    set_global_seed(7)
    assert torch.equal(torch.rand(5), first)


# ---------------------------------------------------------------------------
# Token accounting and token-matched controls
# ---------------------------------------------------------------------------

def test_sample_token_counts_counts_prompt_and_completion():
    samples = [_sample("a", "one two", "three")]
    assert sample_token_counts(samples) == [3]
    assert sample_token_counts(samples, count_fn=len) == [len("one two") + len("three")]


def test_match_token_budget_reaches_budget():
    samples = [_sample(str(i), "w " * 10, "w " * 10) for i in range(10)]
    selected, realised = match_token_budget(samples, token_budget=100, seed=1)
    assert realised >= 100
    assert len(selected) == 5  # each sample is 20 whitespace tokens


def test_match_token_budget_cycles_small_pools():
    samples = [_sample("only", "w " * 30, "")]
    selected, realised = match_token_budget(samples, token_budget=100, seed=1)
    assert realised >= 100
    assert len(selected) == 4


def test_match_token_budget_is_seeded_and_varies():
    samples = [_sample(str(i), "w " * (i + 1), "") for i in range(1, 20)]
    first, _ = match_token_budget(samples, 50, seed=1)
    repeat, _ = match_token_budget(samples, 50, seed=1)
    other, _ = match_token_budget(samples, 50, seed=2)
    assert [s["id"] for s in first] == [s["id"] for s in repeat]
    assert [s["id"] for s in first] != [s["id"] for s in other]


def test_match_token_budget_empty_pool():
    assert match_token_budget([], 100) == ([], 0)


def test_match_token_budget_uses_supplied_training_encoding_counts():
    samples = [_sample("a", "ignored", "ignored"), _sample("b", "ignored", "ignored")]
    selected, realised = match_token_budget(
        samples, 10, seed=1, sample_counts=[6, 4]
    )
    assert realised == 10
    assert len(selected) == 2


def test_match_token_budget_rejects_invalid_sample_counts():
    with pytest.raises(ValueError):
        match_token_budget([_sample("a", "p", "c")], 2, sample_counts=[])
    with pytest.raises(ValueError):
        match_token_budget([_sample("a", "p", "c")], 2, sample_counts=[-1])


def test_training_sequence_counts_apply_chat_template_eos_and_truncation():
    class FakeTokenizer:
        eos_token_id = 99

        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": list(range(len(text.split())))}

        @property
        def chat_template(self):
            return "template"

        def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
            return "CHAT " + messages[0]["content"]

    counts = training_sequence_counts(
        [_sample("a", "one two", "three four five")],
        FakeTokenizer(),
        max_length=5,
        use_chat_template=True,
    )
    assert counts == [{"input_tokens": 5, "supervised_tokens": 2}]


# ---------------------------------------------------------------------------
# Iteration cost accounting
# ---------------------------------------------------------------------------

def test_iteration_stats_serialise_cost_fields():
    stats = IterationStats(
        iteration=2,
        generation_calls=12,
        generation_sequences=30,
        generation_seconds=1.23456,
        verification_calls=9,
        verification_seconds=0.5,
        retrain_seconds=42.0,
    )
    row = stats.as_dict()
    assert row["generation_sequences"] == 30
    assert row["generation_seconds"] == pytest.approx(1.235, abs=1e-3)
    assert row["verification_calls"] == 9
    assert row["retrain_seconds"] == 42.0


def test_zero_replay_ratio_disables_replay():
    trainer = object.__new__(SelfTraining)
    trainer.training_data = [{"id": "translated"}]
    trainer.seed = 1
    replay = [{"id": "replay", "prompt": "p", "completion": "c"}]
    assert trainer.prepare_replay_data(replay, ratio=0.0) == []


def test_replay_ratio_out_of_range_is_rejected():
    trainer = object.__new__(SelfTraining)
    trainer.training_data = [{"id": "translated"}]
    trainer.seed = 1
    with pytest.raises(ValueError, match=r"\[0, 1\)"):
        trainer.prepare_replay_data([], ratio=1.0)


def test_disabled_rationale_reconstruction_uses_sampled_trace():
    trainer = object.__new__(SelfTraining)
    trainer.reconstruct_rationale = False
    trainer._rejected_incomplete = 0
    trainer.rationale_reconstruction = lambda *_: (_ for _ in ()).throw(
        AssertionError("reconstruction must be disabled")
    )
    sample = trainer._add_hard_sample(
        "task-1",
        "def f(x): return x",
        "class Solution { int f(int x) { return x; } }",
        "exploration",
        sampled_reasoning={
            "r_exec": "returns the input",
            "r_plan": "keep an int method",
            "target_code": "candidate code",
        },
    )
    assert sample["r_exec"] == "returns the input"
    assert sample["r_plan"] == "keep an int method"


# ---------------------------------------------------------------------------
# Multi-seed aggregation
# ---------------------------------------------------------------------------

def test_mean_std_sample_variance():
    mean, std = mean_std([0.5, 0.6, 0.7])
    assert mean == pytest.approx(0.6)
    assert std == pytest.approx(0.1)
    assert mean_std([0.5]) == (0.5, 0.0)
    assert mean_std([]) == (0.0, 0.0)


def test_aggregate_metric():
    summary = aggregate_metric(
        [{"ca@1": 0.70}, {"ca@1": 0.74}, {"ca@1": 0.72, "extra": 1}]
    )
    assert summary["n"] == 3
    assert summary["mean"] == pytest.approx(0.72)
    assert summary["min"] == 0.70 and summary["max"] == 0.74
    assert summary["std"] > 0


def test_seed_aggregation_rejects_mixed_protocols_or_duplicate_seeds():
    base = {
        "benchmark": "humaneval_x",
        "method": "semtrans",
        "task_set_sha256": "abc",
        "task_content_sha256": "def",
        "seed": 1,
    }
    validate_run_group([dict(base), dict(base, seed=2)])
    with pytest.raises(ValueError, match="different benchmark"):
        validate_run_group([dict(base), dict(base, seed=2, benchmark="d2")])
    with pytest.raises(ValueError, match="duplicate seeds"):
        validate_run_group([dict(base), dict(base)])


# ---------------------------------------------------------------------------
# False-acceptance audit
# ---------------------------------------------------------------------------

def test_cohens_kappa_known_values():
    labels_a = ["correct"] * 7 + ["incorrect"] * 3
    labels_b = ["correct"] * 7 + ["incorrect"] * 3
    assert cohens_kappa(labels_a, labels_b) == pytest.approx(1.0)
    # 6/10 agreements; marginals 7/3 vs 3/7 -> expected 0.42
    flipped = ["correct", "correct", "correct", "incorrect"] + ["incorrect"] * 6
    kappa = cohens_kappa(labels_a, flipped)
    observed, expected = 0.6, 0.42
    assert kappa == pytest.approx((observed - expected) / (1 - expected))


def test_cohens_kappa_rejects_mismatched_input():
    with pytest.raises(ValueError):
        cohens_kappa(["a"], ["a", "b"])
    with pytest.raises(ValueError):
        cohens_kappa([], [])


def test_false_acceptance_rate():
    labels = ["correct", "correct", "incorrect", "correct"]
    assert false_acceptance_rate(labels) == pytest.approx(0.25)
    assert false_acceptance_rate([]) == 0.0


def test_summarize_counts():
    summary = summarize_counts([1, 2, 2, 3, 10])
    assert summary["n"] == 5
    assert summary["median"] == 2
    assert summary["min"] == 1 and summary["max"] == 10
    assert summary["distribution"]["2"] == 2
    assert summarize_counts([])["n"] == 0


def test_select_audit_rows_only_passed_and_seeded():
    rows = [
        {"id": f"t{i}", "passed": i % 2 == 0, "prediction": "x"} for i in range(20)
    ]
    sampled = select_audit_rows(rows, 5, seed=3, predicate="passed")
    assert len(sampled) == 5
    assert all(row["passed"] for row in sampled)
    assert all("annotator1" in row and row["annotator1"] == "" for row in sampled)
    assert [r["id"] for r in select_audit_rows(rows, 5, seed=3, predicate="passed")] == [
        r["id"] for r in sampled
    ]


# ---------------------------------------------------------------------------
# CoT baseline (Stage II ablation, reviewer concern #7/#10)
# ---------------------------------------------------------------------------

def test_cot_prompt_renders_source_and_constraints():
    prompt = build_cot_translation_prompt("def add(a, b):\n    return a + b")
    assert "def add(a, b):" in prompt
    assert "class named `Solution`" in prompt
    assert "step by step" in prompt.lower()
    # The CoT ablation must NOT prescribe the verifiable three-step structure.
    assert "Step 1 - Execution Semantics Understanding" not in prompt


def test_cot_output_extraction_uses_shared_postprocessing():
    fake_output = (
        "The function adds two numbers, so in Java we return a + b.\n\n"
        "```java\nclass Solution {\n    public int add(int a, int b) {\n"
        "        return a + b;\n    }\n}\n```\n"
    )
    extracted = extract_java_code(fake_output)
    assert "class Solution" in extracted
    assert "return a + b;" in extracted


def test_baseline_methods_share_interface():
    # Same construction and batch signature as used by evaluate.py --method.
    assert hasattr(DirectTranslator, "batch_translate")
    assert hasattr(CoTTranslator, "batch_translate")
    assert issubclass(CoTTranslator, DirectTranslator)
    assert "{source_code}" in DirectTranslator.prompt_template


def test_auto_device_uses_accelerate_device_map_without_single_card_move(monkeypatch):
    import torch
    import semtrans.utils.model_utils as model_utils

    calls = {}

    class FakeModel:
        def eval(self):
            return self

        def to(self, device):
            raise AssertionError("auto device_map must not move the model to one card")

    def fake_from_pretrained(path, **kwargs):
        calls["path"] = path
        calls.update(kwargs)
        return FakeModel()

    monkeypatch.setattr(model_utils, "resolve_model_reference", lambda name: "/local/model")
    monkeypatch.setattr(model_utils.AutoModelForCausalLM, "from_pretrained", fake_from_pretrained)
    model = model_utils.load_model("unused", device="auto", dtype=torch.bfloat16)
    assert isinstance(model, FakeModel)
    assert calls == {
        "path": "/local/model", "dtype": torch.bfloat16, "device_map": "auto"
    }


def test_deepseek_generation_decodes_exposed_gpt_markers():
    from semtrans.utils.model_utils import decode_generated_text

    class Tokenizer:
        name_or_path = "DeepSeek-Coder-V2-Lite-Instruct"

        def decode(self, sequence, skip_special_tokens):
            return "intĠmain()Ċ{ĉreturnĠ0;Ċ}"

    assert decode_generated_text(Tokenizer(), []) == "int main()\n{\treturn 0;\n}"


def test_gpt_oss_decoding_keeps_only_the_final_channel():
    from semtrans.utils.model_utils import decode_generated_text

    class Tokenizer:
        name_or_path = "gpt-oss-20b"

        def decode(self, sequence, skip_special_tokens):
            return "analysisprivate reasoningassistantfinal```cpp\nint main(){}\n```"

    assert decode_generated_text(Tokenizer(), []) == "```cpp\nint main(){}\n```"
