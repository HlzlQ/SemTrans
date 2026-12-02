"""
Guard that the default configuration matches the paper's reported setting.

The paper (Section "Experiments") specifies: Qwen2.5-Coder-7B-Instruct, AdamW with
beta1=0.9 / beta2=0.999 / weight decay 0.01, peak lr 1e-5, linear warm-up over the
first 3% of steps then cosine decay, effective batch size 64, max length 4096,
BF16, lambda=1, two Stage I epochs, five Stage III iterations, T_low=0.2,
T_high=0.8, K=5, T_max=3, 10% replay.
"""

from __future__ import annotations

import os

import pytest

from semtrans.utils.config import get, load_config, merge

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(REPO_ROOT, "configs", "default_config.yaml")
SMOKE_CONFIG = os.path.join(REPO_ROOT, "configs", "smoke_config.yaml")


@pytest.fixture(scope="module")
def config():
    """Load the default configuration."""
    return load_config(DEFAULT_CONFIG)


def test_base_model_is_the_paper_model(config):
    assert get(config, "model.base_model") == "Qwen/Qwen2.5-Coder-7B-Instruct"


def test_optimiser_matches_the_paper(config):
    assert get(config, "training.learning_rate") == pytest.approx(1e-5)
    assert get(config, "training.weight_decay") == pytest.approx(0.01)
    assert get(config, "training.adam_beta1") == pytest.approx(0.9)
    assert get(config, "training.adam_beta2") == pytest.approx(0.999)
    assert get(config, "training.lr_scheduler_type") == "cosine"
    assert get(config, "training.warmup_ratio") == pytest.approx(0.03)
    assert get(config, "training.optim") == "adamw_torch"


def test_effective_batch_size_is_64(config):
    per_device = get(config, "training.per_device_batch_size")
    accumulation = get(config, "training.gradient_accumulation_steps")
    assert per_device == 2
    assert per_device * accumulation == 64


def test_sequence_length_and_precision(config):
    assert get(config, "model.max_length") == 4096
    assert get(config, "training.bf16") is True
    assert str(get(config, "model.dtype")).lower() in {"bfloat16", "bf16"}


def test_stage_settings_match_the_paper(config):
    assert get(config, "stage1.lambda_weight") == pytest.approx(1.0)
    assert get(config, "stage1.num_epochs") == 2
    assert get(config, "stage3.num_iterations") == 5
    assert get(config, "stage3.t_low") == pytest.approx(0.2)
    assert get(config, "stage3.t_high") == pytest.approx(0.8)
    assert get(config, "stage3.k_exploration") == 5
    assert get(config, "stage3.t_max_repair") == 3
    assert get(config, "stage3.experience_replay_ratio") == pytest.approx(0.1)


def test_smoke_config_is_a_smaller_variant():
    smoke = load_config(SMOKE_CONFIG)
    assert get(smoke, "model.base_model") == "Qwen/Qwen2.5-Coder-0.5B-Instruct"
    assert get(smoke, "stage1.num_samples") <= 64
    assert get(smoke, "stage3.num_tasks") <= 10
    # The smoke run must still exercise every mechanism, just with smaller budgets.
    assert get(smoke, "stage3.num_iterations") >= 1
    assert get(smoke, "stage3.k_exploration") >= 1
    assert get(smoke, "stage3.t_max_repair") >= 1
    assert get(smoke, "stage1.max_steps") > 0


def test_stage2_budget_covers_the_small_model_plan():
    """
    The smoke budget must be large enough for the 0.5B model to reach its code
    block; a 512-token budget reliably truncated inside R_plan in practice.
    """
    for path in (DEFAULT_CONFIG, SMOKE_CONFIG):
        config = load_config(path)
        assert get(config, "stage2.max_new_tokens") >= 1024, path


def test_merge_is_recursive_and_non_mutating():
    base = {"a": {"b": 1, "c": 2}, "d": 3}
    override = {"a": {"c": 9}, "e": 5}
    merged = merge(base, override)
    assert merged == {"a": {"b": 1, "c": 9}, "d": 3, "e": 5}
    assert base == {"a": {"b": 1, "c": 2}, "d": 3}


def test_missing_keys_return_defaults(config):
    assert get(config, "does.not.exist", "fallback") == "fallback"
    assert get(config, "model.base_model.nested", None) is None
