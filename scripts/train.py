#!/usr/bin/env python3
"""
Training driver for SemTrans.

Stages
------
``--stage 1``  execution-semantics warm-up on PyX (produces M0).
``--stage 3``  iterative self-training from M0 using execution feedback.
``--stage all`` Stage I followed by Stage III.

Examples
--------
::

    export PYTHONPATH="$PWD"

    # Paper setting (7B, full PyX, 5 iterations)
    python scripts/train.py --config configs/default_config.yaml --stage 1

    # Smoke setting (0.5B, 48 samples, 6 steps)
    python scripts/train.py --config configs/smoke_config.yaml --stage 1
    python scripts/train.py --config configs/smoke_config.yaml --stage 3
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from typing import Any, Dict, List, Optional

from semtrans.stages import ExecutionSemanticsWarmup, SelfTraining, StructuredReasoning
from semtrans.utils.config import (
    get,
    load_config,
    require_data_path,
    resolve_data_path,
    training_section,
)
from semtrans.utils.data_utils import load_pyx_dataset, sample_pyx_records
from semtrans.utils.task_pool import (
    load_d2_records,
    load_or_build_task_pool,
    split_task_pool,
)


def _model_settings(config: Dict[str, Any]) -> Dict[str, Any]:
    """Extract model settings shared by all stages."""
    return {
        "model_name": get(config, "model.base_model"),
        "device": get(config, "model.device"),
        "dtype": get(config, "model.dtype"),
        "use_chat_template": bool(get(config, "model.use_chat_template", True)),
        "seed": int(get(config, "model.seed", 42)),
    }


def _deepspeed_config(config: Dict[str, Any]) -> Optional[str]:
    """
    Resolve the optional ``training.deepspeed`` config path (repo-relative).
    """
    path = (config.get("training") or {}).get("deepspeed")
    if not path:
        return None
    if not os.path.isabs(path):
        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        candidate = os.path.join(repo_root, path)
        if os.path.exists(candidate):
            return candidate
    return path


def train_stage1(config: Dict[str, Any]) -> str:
    """
    Run Stage I and return the checkpoint directory.

    Args:
        config: Full configuration.

    Returns:
        Path to the Stage I checkpoint.
    """
    print("\n" + "=" * 70)
    print("STAGE I: EXECUTION SEMANTICS WARM-UP")
    print("=" * 70)

    model = _model_settings(config)
    stage1 = config.get("stage1") or {}
    training = training_section(config)

    pyx_path = require_data_path(get(config, "data.pyx_dataset"), "pyx")
    num_samples = stage1.get("num_samples")
    pyx_records = load_pyx_dataset(pyx_path, limit=None)
    if num_samples:
        # PyX is grouped by task type, so sample across the whole corpus rather
        # than taking a head slice (which would be intent-only).
        pyx_records = sample_pyx_records(
            pyx_records, int(num_samples), seed=model["seed"]
        )
    if not pyx_records:
        raise RuntimeError(f"no PyX records loaded from {pyx_path}")

    warmup = ExecutionSemanticsWarmup(
        model_name=model["model_name"],
        lambda_weight=float(get(config, "stage1.lambda_weight", 1.0)),
        device=model["device"],
        dtype=model["dtype"],
        load_model_now=True,
        gradient_checkpointing=bool(
            get(config, "stage1.gradient_checkpointing", False)
        ),
    )

    # Ablation arms (reviewer concern #7):
    #   control_mode "full"        -> the proposed three-task warm-up;
    #   control_mode "intent_only" -> code-only control (NL->code supervision
    #                                 only, no execution-trace tasks);
    #   match_tokens true          -> resample the control arm toward the full
    #                                 arm's input-token budget after training encoding.
    control_mode = str(stage1.get("control_mode", "full"))
    match_tokens = bool(stage1.get("match_tokens", False))
    if control_mode not in ("full", "intent_only"):
        raise ValueError(f"unknown stage1.control_mode: {control_mode!r}")

    import time as _time

    from semtrans.utils.data_utils import (
        match_token_budget,
        training_sequence_counts,
        summarize_samples,
    )
    from semtrans.utils import run_metadata as _meta

    stage1_start = _time.perf_counter()
    started_at = _meta.utc_now()

    token_stats: Dict[str, Any] = {}
    if control_mode == "full" and not match_tokens:
        samples = warmup.prepare_pyx_data(pyx_records)
    else:
        full_samples = warmup.prepare_pyx_data(pyx_records)
        full_encoding = training_sequence_counts(
            full_samples,
            warmup.tokenizer,
            max_length=int(get(config, "model.max_length", 4096)),
            use_chat_template=model["use_chat_template"],
        )
        full_counts = [row["input_tokens"] for row in full_encoding]
        full_budget = sum(full_counts)
        token_stats["full_arm_tokens"] = full_budget
        if control_mode == "full":
            samples = full_samples
        else:
            control_samples = warmup.prepare_pyx_data(
                pyx_records, task_types=["intent"]
            )
            if match_tokens:
                control_encoding = training_sequence_counts(
                    control_samples,
                    warmup.tokenizer,
                    max_length=int(get(config, "model.max_length", 4096)),
                    use_chat_template=model["use_chat_template"],
                )
                samples, realised = match_token_budget(
                    control_samples,
                    full_budget,
                    seed=model["seed"],
                    sample_counts=[row["input_tokens"] for row in control_encoding],
                )
                token_stats["control_realised_tokens"] = realised
                print(
                    f"Token-matched control: budget={full_budget} tokens, "
                    f"realised={realised} tokens with {len(samples)} intent-only samples"
                )
            else:
                samples = control_samples

    encoded_counts = training_sequence_counts(
        samples,
        warmup.tokenizer,
        max_length=int(get(config, "model.max_length", 4096)),
        use_chat_template=model["use_chat_template"],
    )
    counts = [row["input_tokens"] for row in encoded_counts]
    token_stats.update(
        {
            "train_tokens": sum(counts),
            "num_samples": len(samples),
            "avg_sample_tokens": (sum(counts) / len(counts)) if counts else 0,
            "max_sample_tokens": max(counts) if counts else 0,
            "supervised_tokens": sum(row["supervised_tokens"] for row in encoded_counts),
            "token_count_scope": "one encoded pass; includes chat template, EOS, and truncation",
            "budget_overshoot_tokens": (
                max(0, sum(counts) - int(token_stats.get("full_arm_tokens", sum(counts))))
                if match_tokens
                else 0
            ),
        }
    )

    output_dir = get(config, "stage1.output_dir", "./models/stage1_warmup")
    warmup.train(
        samples=samples,
        output_dir=output_dir,
        num_epochs=int(get(config, "stage1.num_epochs", 2)),
        batch_size=int(training["per_device_batch_size"]),
        gradient_accumulation_steps=int(training["gradient_accumulation_steps"]),
        learning_rate=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
        warmup_ratio=float(training["warmup_ratio"]),
        save_steps=int(training["save_steps"]),
        logging_steps=int(training["logging_steps"]),
        max_length=int(get(config, "model.max_length", 4096)),
        max_steps=int(stage1.get("max_steps", -1)),
        use_chat_template=model["use_chat_template"],
        seed=model["seed"],
        deepspeed=_deepspeed_config(config),
    )

    stage1_wall = _time.perf_counter() - stage1_start
    _meta.write_metadata(
        output_dir,
        "stage1_run_metadata.json",
        {
            "stage": "stage1",
            "started_at": started_at,
            "seed": model["seed"],
            "control_mode": control_mode,
            "match_tokens": match_tokens,
            "pyx_records": len(pyx_records),
            "task_distribution": summarize_samples(samples),
            "tokens": token_stats,
            "hyperparameters": {
                "num_epochs": int(get(config, "stage1.num_epochs", 2)),
                "per_device_batch_size": int(training["per_device_batch_size"]),
                "gradient_accumulation_steps": int(
                    training["gradient_accumulation_steps"]
                ),
                "learning_rate": float(training["learning_rate"]),
                "weight_decay": float(training["weight_decay"]),
                "warmup_ratio": float(training["warmup_ratio"]),
                "max_length": int(get(config, "model.max_length", 4096)),
                "lambda_weight": float(get(config, "stage1.lambda_weight", 1.0)),
            },
            "wall_seconds": round(stage1_wall, 3),
            "engaged_gpus": _meta.engaged_gpus(),
            "gpu_hours": round(_meta.gpu_hours(stage1_wall), 4),
        },
    )

    print(f"\nStage I complete. Checkpoint: {output_dir}")
    return output_dir


def train_stage3(config: Dict[str, Any], base_model_path: Optional[str] = None) -> str:
    """
    Run Stage III and return the last iteration's checkpoint.

    Args:
        config: Full configuration.
        base_model_path: Override for M0; defaults to ``stage1.output_dir``.

    Returns:
        Path to the final iteration checkpoint.
    """
    print("\n" + "=" * 70)
    print("STAGE III: SELF-TRAINING WITH EXECUTION FEEDBACK")
    print("=" * 70)

    model = _model_settings(config)
    stage3 = config.get("stage3") or {}
    training = training_section(config)
    base_model_path = base_model_path or get(config, "stage1.output_dir")

    reasoning = StructuredReasoning(
        model_path=base_model_path,
        device=model["device"],
        temperature=float(get(config, "stage3.t_low", 0.2)),
        dtype=model["dtype"],
        max_model_len=int(get(config, "model.max_length", 4096)),
        use_chat_template=model["use_chat_template"],
    )

    self_training = SelfTraining(
        base_model_path=base_model_path,
        structured_reasoning_module=reasoning,
        device=model["device"],
        t_low=float(get(config, "stage3.t_low", 0.2)),
        t_high=float(get(config, "stage3.t_high", 0.8)),
        k_exploration=int(get(config, "stage3.k_exploration", 5)),
        t_max_repair=int(get(config, "stage3.t_max_repair", 3)),
        max_new_tokens=int(get(config, "stage3.max_new_tokens", 1600)),
        seed=model["seed"],
        reconstruct_rationale=bool(get(config, "stage3.reconstruct_rationale", True)),
        retrain_from_base=bool(get(config, "stage3.retrain_from_base", True)),
    )

    d2_path = require_data_path(get(config, "data.d2_dataset"), "d2")
    num_tasks = stage3.get("num_tasks")
    heldout_size = int(stage3.get("heldout_size", 5))
    # The monitoring subset must be disjoint from the unlabeled pool, otherwise
    # the reported CA@1 is measured on tasks the sampler has just trained on.
    d2_records = load_d2_records(d2_path)
    # Pool construction runs every D2 reference program under a timeout, which
    # is slow and slightly nondeterministic; cache the result so restarts and
    # ablation runs share one byte-identical pool.
    pool_cache = os.path.join(
        os.path.dirname(os.path.abspath(d2_path)), ".task_pool_cache.json"
    )
    candidate_tasks, pool_stats = load_or_build_task_pool(
        d2_records, cache_path=pool_cache
    )
    tasks, heldout_tasks = split_task_pool(
        candidate_tasks,
        heldout_size=heldout_size,
        train_size=int(num_tasks) if num_tasks is not None else None,
        seed=model["seed"],
    )
    if not tasks:
        raise RuntimeError(f"no usable Stage III tasks could be built from {d2_path}")
    print(f"Stage III task pool: {json.dumps(pool_stats.as_dict())}")
    print(f"Sampling pool: {len(tasks)} tasks; monitoring subset: {len(heldout_tasks)} disjoint tasks")

    pyx_path = resolve_data_path(get(config, "data.pyx_dataset"), kind="pyx")
    mono_data = load_pyx_dataset(pyx_path) if pyx_path else []
    if mono_data:
        mono_data = sample_pyx_records(mono_data, size=2000, seed=model["seed"])

    train_kwargs = {
        "num_epochs": int(get(config, "stage3.num_epochs", 1)),
        "batch_size": int(training["per_device_batch_size"]),
        "gradient_accumulation_steps": int(training["gradient_accumulation_steps"]),
        "learning_rate": float(training["learning_rate"]),
        "weight_decay": float(training["weight_decay"]),
        "warmup_ratio": float(training["warmup_ratio"]),
        "max_length": int(get(config, "model.max_length", 4096)),
        "max_steps": int(get(config, "stage3.max_steps", -1)),
        "logging_steps": int(training["logging_steps"]),
        "gradient_checkpointing": bool(
            get(config, "stage3.gradient_checkpointing", False)
        ),
        "deepspeed": _deepspeed_config(config),
        "seed": model["seed"],
        "use_chat_template": model["use_chat_template"],
    }

    output_base = get(config, "stage3.output_dir", "./models/self_training")
    num_iterations = int(get(config, "stage3.num_iterations", 5))
    rows, training_data = self_training.run_self_training(
        unlabeled_tasks=tasks,
        mono_data=mono_data,
        num_iterations=num_iterations,
        output_base_dir=output_base,
        experiment_name="semtrans",
        replay_ratio=float(get(config, "stage3.experience_replay_ratio", 0.1)),
        heldout_tasks=heldout_tasks if heldout_tasks else None,
        heldout_size=heldout_size,
        resume=bool(stage3.get("resume", False)),
        train_kwargs=train_kwargs,
    )

    final_dir = os.path.join(output_base, f"semtrans_iter{num_iterations}")
    print("\n" + "-" * 70)
    print("Stage III monitoring (greedy CA@1 on the held-out subset):")
    for row in rows:
        print(
            f"  {row.get('tag', '?'):<10} {row.get('passed', 0)}/{row.get('total', 0)} "
            f"= {row.get('ca@1', 0.0) * 100:.1f}%"
        )
    print("-" * 70)
    print(f"Training samples collected: {len(training_data)}")
    print(f"Stage III complete. Final checkpoint: {final_dir}")
    return final_dir


def main(argv: Optional[List[str]] = None) -> int:
    """
    Parse arguments and run the requested stages.

    Args:
        argv: Argument list (defaults to ``sys.argv[1:]``).

    Returns:
        Process exit code.
    """
    parser = argparse.ArgumentParser(
        description="Train SemTrans (Stage I warm-up and/or Stage III self-training)"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default_config.yaml",
        help="Path to the YAML configuration file",
    )
    parser.add_argument(
        "--stage",
        type=str,
        choices=["1", "3", "all"],
        default="all",
        help="Which stage to run",
    )
    parser.add_argument(
        "--base_model_path",
        type=str,
        default=None,
        help="Override M0 for Stage III (defaults to stage1.output_dir)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override model.seed (multi-seed ablation runs)",
    )
    args = parser.parse_args(argv)

    # Under torchrun the sampling phase of Stage III runs before any Trainer
    # call, so the process group must exist before the stages start; otherwise
    # every rank would sample the full task pool instead of a shard.
    if os.environ.get("WORLD_SIZE") and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        import torch
        import torch.distributed as dist

        if dist.is_available() and not dist.is_initialized():
            # Stage III ranks reach the merge collectives hours apart (sampling
            # shards finish at very different times), so the default 10-minute
            # NCCL watchdog timeout aborts the whole job. Allow a full sampling
            # iteration of skew.
            dist.init_process_group(
                backend="nccl", timeout=datetime.timedelta(hours=12)
            )
            torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))

    config = load_config(args.config)
    if args.seed is not None:
        config.setdefault("model", {})["seed"] = args.seed
        # Keep per-arm outputs from different seeds separate.
        for stage in ("stage1", "stage3"):
            section = config.get(stage)
            if section and section.get("output_dir"):
                section["output_dir"] = f"{section['output_dir']}_seed{args.seed}"

    # Seed every RNG (python/numpy/torch) before any data sampling or model
    # work, so multi-seed ablation runs differ *only* through model.seed.
    from semtrans.utils.seed_utils import set_global_seed

    set_global_seed(int(get(config, "model.seed", 42)))

    base_model_path = args.base_model_path

    if args.stage in ("1", "all"):
        base_model_path = train_stage1(config)

    if args.stage in ("3", "all"):
        train_stage3(config, base_model_path=base_model_path)

    print("\n" + "=" * 70)
    print("TRAINING COMPLETED")
    print("=" * 70)
    return 0


if __name__ == "__main__":
    sys.exit(main())
