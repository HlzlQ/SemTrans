"""
Tests for Stage III training-sample construction.

The bug this guards against: the original skeleton trained on samples without
``labels`` and mixed replay samples (``nl``/``response``) with translation
samples (``source_code``/``target_code``), which crashes inside the HF Trainer.
Here every sample is validated for a complete prompt/completion pair that the
Stage II parser can read back, and replay formatting goes through the same
adapter.
"""

from __future__ import annotations

import os

import pytest

from semtrans.stages.stage2_reasoning import is_complete_reasoning, parse_structured_output
from semtrans.stages.stage3_selftraining import SelfTraining
from semtrans.utils.data_utils import DataCollatorForCausalLM, make_lm_dataset

D2_PATH = os.environ.get(
    "SEMTRANS_D2_PATH",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "D2.jsonl")),
)
PYX_PATH = os.environ.get(
    "SEMTRANS_PYX_PATH",
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "data", "PyX", "pyx.jsonl")
    ),
)


def test_training_sample_has_all_steps_and_round_trips():
    sample = SelfTraining.make_training_sample(
        "t0",
        "def add(a, b):\n    return a + b\n",
        "Adds two numbers.",
        "Map to int add(int, int).",
        "class Solution { public int add(int a, int b) { return a + b; } }",
        "direct",
    )
    assert set(sample) >= {
        "id",
        "source_code",
        "r_exec",
        "r_plan",
        "target_code",
        "origin",
        "prompt",
        "completion",
    }
    parsed = parse_structured_output(sample["completion"])
    assert is_complete_reasoning(parsed)
    assert parsed["target_code"].strip() == sample["target_code"].strip()
    # The prompt contains the Python source and is what inference will use.
    assert "def add(a, b)" in sample["prompt"]


def test_empty_reasoning_still_produces_a_parsable_target():
    sample = SelfTraining.make_training_sample(
        "t0", "def f(): pass", "", "", "class Solution { void f() {} }", "repair"
    )
    assert is_complete_reasoning(parse_structured_output(sample["completion"]))


def test_replay_samples_go_through_the_stage1_adapter():
    pytest.importorskip("transformers")
    from semtrans.utils.config import resolve_data_path

    path = resolve_data_path(PYX_PATH, kind="pyx")
    if not path:
        pytest.skip("PyX corpus not available")

    from semtrans.utils.data_utils import load_pyx_dataset

    records = load_pyx_dataset(path, limit=6)
    trainer = SelfTraining.__new__(SelfTraining)  # bypass model loading
    trainer.seed = 0
    trainer.training_data = [
        {"prompt": "p", "completion": "c"} for _ in range(9)
    ]
    replay = trainer.prepare_replay_data(records, ratio=0.1)
    # 9 translation samples at a 10% replay share -> 1 replay sample.
    assert len(replay) == 1
    assert "prompt" in replay[0] and "completion" in replay[0]
    assert replay[0]["origin"] == "replay"


def test_replay_ratio_scales_with_the_translation_set():
    trainer = SelfTraining.__new__(SelfTraining)
    trainer.seed = 0
    formatted_pool = [
        {"id": str(index), "prompt": "p", "completion": "c"} for index in range(100)
    ]

    trainer.training_data = [{"prompt": "p", "completion": "c"} for _ in range(90)]
    replay = trainer.prepare_replay_data(formatted_pool, ratio=0.1)
    assert len(replay) == 10, "90/10 keeps the documented 10% replay share"

    trainer.training_data = []
    assert trainer.prepare_replay_data(formatted_pool, ratio=0.1) == []


def test_train_model_rejects_malformed_samples():
    trainer = SelfTraining.__new__(SelfTraining)
    trainer.base_model_path = "unused"
    with pytest.raises(ValueError):
        trainer.train_model([], "/tmp/x")
    with pytest.raises(ValueError):
        trainer.train_model([{"prompt": "p"}], "/tmp/x")


def test_tokenized_dataset_produces_labels_and_collates():
    pytest.importorskip("transformers")
    import transformers

    candidates = [
        os.environ.get("SEMTRANS_TOKENIZER_PATH"),
    ]
    tokenizer_path = next((p for p in candidates if p and os.path.exists(p)), None)
    if tokenizer_path is None:
        pytest.skip("no local tokenizer available")

    tokenizer = transformers.AutoTokenizer.from_pretrained(tokenizer_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    samples = [
        SelfTraining.make_training_sample(
            "t0", "def add(a, b): return a + b", "Adds.", "Use ints.",
            "class Solution { int add(int a,int b){return a+b;} }", "direct",
        ),
        SelfTraining.make_training_sample(
            "t1", "def f(): return 1", "Constant.", "Return literal.",
            "class Solution { int f(){return 1;} }", "direct",
        ),
    ]
    dataset = make_lm_dataset(samples, tokenizer, max_length=256, use_chat_template=False)
    item = dataset[0]
    assert len(item["input_ids"]) == len(item["labels"])
    supervised = [index for index, label in enumerate(item["labels"]) if label != -100]
    assert supervised, "the completion must contribute to the loss"
    first_supervised = supervised[0]
    assert first_supervised > 0, "some of the prompt must be masked"
    assert all(label == -100 for label in item["labels"][:first_supervised])

    batch = DataCollatorForCausalLM(tokenizer)([dataset[0], dataset[1]])
    assert batch["input_ids"].shape == batch["labels"].shape
    assert batch["input_ids"].shape[0] == 2
    # Right padding: attention mask must be 1 up to the real length.
    lengths = [len(dataset[0]["input_ids"]), len(dataset[1]["input_ids"])]
    assert int(batch["attention_mask"][0].sum()) == lengths[0]
    assert int(batch["attention_mask"][1].sum()) == lengths[1]


class TestSamplingModelProgression:
    """
    Regression guard: iteration i must sample with M_{i-1}, while retraining
    always restarts from M0.  An earlier version reloaded M0 for sampling every
    iteration, which silently made the loop a repeated one-shot experiment.
    """

    def _trainer(self, tmp_path):
        trainer = SelfTraining.__new__(SelfTraining)
        trainer.base_model_path = "M0"
        return trainer

    def test_first_iteration_samples_with_m0(self, tmp_path):
        trainer = self._trainer(tmp_path)
        assert (
            trainer._previous_iteration_checkpoint(str(tmp_path), "semtrans", 1) == "M0"
        )
        assert (
            trainer._previous_iteration_checkpoint(str(tmp_path), "semtrans", 0) == "M0"
        )

    def test_later_iterations_sample_with_the_previous_checkpoint(self, tmp_path):
        trainer = self._trainer(tmp_path)
        for name in ("semtrans_iter1", "semtrans_iter2"):
            (tmp_path / name).mkdir()
            (tmp_path / name / "model.safetensors").touch()
        assert trainer._previous_iteration_checkpoint(
            str(tmp_path), "semtrans", 2
        ) == str(tmp_path / "semtrans_iter1")
        assert trainer._previous_iteration_checkpoint(
            str(tmp_path), "semtrans", 3
        ) == str(tmp_path / "semtrans_iter2")

    def test_incomplete_previous_checkpoint_falls_back_to_m0(self, tmp_path):
        # A crash during retraining leaves an empty directory behind; sampling
        # must not load it.
        trainer = self._trainer(tmp_path)
        (tmp_path / "semtrans_iter1").mkdir()
        assert (
            trainer._previous_iteration_checkpoint(str(tmp_path), "semtrans", 2)
            == "M0"
        )

    def test_missing_previous_checkpoint_falls_back_to_m0(self, tmp_path):
        trainer = self._trainer(tmp_path)
        assert (
            trainer._previous_iteration_checkpoint(str(tmp_path), "semtrans", 4) == "M0"
        )

    def test_resume_point_detection(self, tmp_path):
        from semtrans.stages.stage3_selftraining import _find_resume_point

        for name in ("semtrans_iter1", "semtrans_iter2"):
            (tmp_path / name).mkdir()
            (tmp_path / name / "model.safetensors").touch()
        found = _find_resume_point(str(tmp_path), "semtrans")
        assert found is not None
        assert found[0] == 3
        assert _find_resume_point(str(tmp_path / "empty"), "semtrans") is None

    def test_resume_point_skips_incomplete_iteration_dir(self, tmp_path):
        from semtrans.stages.stage3_selftraining import _find_resume_point

        (tmp_path / "semtrans_iter1").mkdir()
        (tmp_path / "semtrans_iter1" / "model.safetensors").touch()
        # Empty directory left by a crash during iteration 2 retraining.
        (tmp_path / "semtrans_iter2").mkdir()
        found = _find_resume_point(str(tmp_path), "semtrans")
        assert found is not None
        assert found[0] == 2
