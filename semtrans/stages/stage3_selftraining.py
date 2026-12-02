"""
Stage III: Self-Training with Execution Feedback.

Implements the generation -> verification -> noise-reduction -> retraining loop:

* **Hierarchical sampling**: one low-temperature direct attempt, then ``K``
  high-temperature candidates, then at most ``T_max`` error-feedback repairs.
* **Real verification**: every candidate is compiled with ``javac`` and executed
  against its Java test harness (see :mod:`semtrans.utils.java_runner`).  A
  candidate enters the training set only if all tests pass.
* **Rationale reconstruction**: hard samples (solved by exploration or repair)
  have their reasoning trace regenerated conditioned on the verified code, so the
  supervision is aligned with the final program.
* **Training initialization**: by default each iteration restarts from M0; the
  incremental-training ablation can initialize from the previous checkpoint.
  Both train on the cumulative dataset plus the configured Stage I replay.

All training samples share a single schema::

    {"id", "source_code", "r_exec", "r_plan", "target_code", "origin",
     "prompt", "completion"}

``prompt`` is :func:`semtrans.prompts.build_translation_prompt` of the source and
``completion`` is :func:`semtrans.prompts.format_reasoning_target` of the three
steps -- exactly the prompt and target format
:class:`semtrans.stages.stage2_reasoning.StructuredReasoning` consumes at
inference, which is what keeps Stage II parsing and Stage III training mutually
consistent.
"""

from __future__ import annotations

import gc
import glob
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from transformers import Trainer, TrainingArguments

from semtrans.prompts import (
    build_reconstruction_prompt,
    build_repair_prompt,
    build_translation_prompt,
    format_reasoning_target,
)
from semtrans.stages.stage2_reasoning import (
    StructuredReasoning,
    is_complete_reasoning,
    parse_structured_output,
)
from semtrans.utils.data_utils import (
    DataCollatorForCausalLM,
    build_stage1_samples,
    make_lm_dataset,
)
from semtrans.utils.evaluation import evaluate_translation, verify_java_prediction
from semtrans.utils.java_runner import JavaTestResult
from semtrans.utils.model_utils import (
    has_chat_template,
    load_model,
    load_tokenizer,
    resolve_device,
    resolve_dtype,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

DEFAULT_R_EXEC = (
    "The program is executed symbolically to determine its input/output behaviour, "
    "control flow and variable types."
)
DEFAULT_R_PLAN = (
    "The behaviour is reproduced in Java with equivalent types, data structures and "
    "control flow inside class Solution."
)

ORIGIN_DIRECT = "direct"
ORIGIN_EXPLORATION = "exploration"
ORIGIN_REPAIR = "repair"
ORIGIN_REPLAY = "replay"


def _distributed_context() -> Tuple[int, int]:
    """
    Return ``(world_size, rank)`` for the current process.

    Returns ``(1, 0)`` when not launched under ``torchrun``/distributed, so all
    call sites degrade to the original single-process behaviour.
    """
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_world_size(), torch.distributed.get_rank()
    return 1, 0


def _all_gather_object(obj):
    """
    All-gather a picklable object across ranks (identity when single-process).
    """
    world_size, _ = _distributed_context()
    if world_size == 1:
        return [obj]
    gathered = [None] * world_size
    torch.distributed.all_gather_object(gathered, obj)
    return gathered


def _shard(items: Sequence, rank: int, world_size: int) -> list:
    """Deterministic interleaved shard of ``items`` for ``rank``."""
    if world_size == 1:
        return list(items)
    return list(items)[rank::world_size]


@dataclass
class IterationStats:
    """Per-iteration accounting of the sampling stage."""
    iteration: int = 0
    tasks: int = 0
    solved_direct: int = 0
    solved_exploration: int = 0
    solved_repair: int = 0
    unsolved: int = 0
    reconstructions: int = 0
    rejected_incomplete_reasoning: int = 0
    cumulative_samples: int = 0
    replay_samples: int = 0
    training_samples: int = 0
    unique_cumulative_tasks: int = 0
    training_input_tokens_per_epoch: int = 0
    training_supervised_tokens_per_epoch: int = 0
    optimizer_steps: int = 0
    # Cost accounting (reviewer concern #6): how much generation and
    # compilation/test verification one iteration consumes.
    generation_calls: int = 0
    generation_sequences: int = 0
    generation_seconds: float = 0.0
    verification_calls: int = 0
    verification_seconds: float = 0.0
    retrain_seconds: float = 0.0

    def as_dict(self) -> Dict[str, object]:
        """Return a JSON-serialisable summary."""
        return {
            "iteration": self.iteration,
            "tasks": self.tasks,
            "solved_direct": self.solved_direct,
            "solved_exploration": self.solved_exploration,
            "solved_repair": self.solved_repair,
            "unsolved": self.unsolved,
            "reconstructions": self.reconstructions,
            "rejected_incomplete_reasoning": self.rejected_incomplete_reasoning,
            "cumulative_samples": self.cumulative_samples,
            "replay_samples": self.replay_samples,
            "training_samples": self.training_samples,
            "unique_cumulative_tasks": self.unique_cumulative_tasks,
            "training_input_tokens_per_epoch": self.training_input_tokens_per_epoch,
            "training_supervised_tokens_per_epoch": self.training_supervised_tokens_per_epoch,
            "optimizer_steps": self.optimizer_steps,
            "generation_calls": self.generation_calls,
            "generation_sequences": self.generation_sequences,
            "generation_seconds": round(self.generation_seconds, 3),
            "verification_calls": self.verification_calls,
            "verification_seconds": round(self.verification_seconds, 3),
            "retrain_seconds": round(self.retrain_seconds, 3),
        }


def _release_training_engine(trainer):
    """
    Fully release a finished Trainer/DeepSpeed engine.

    Dropping the local reference is not enough: Accelerate keeps the wrapped
    model, optimizer and DeepSpeed engine reachable from its singleton state,
    which at the 7B scale leaves tens of GB per rank resident and OOMs the
    next retrain.  Resets only ``AcceleratorState`` -- ``PartialState`` holds
    the process group and must stay intact for the merge collectives.

    Returns:
        ``None`` so callers can write ``trainer = _release_training_engine(trainer)``.
    """
    if trainer is not None:
        try:
            trainer.accelerator.free_memory()
        except Exception:  # noqa: BLE001 - teardown must never crash the run
            logger.warning("accelerator.free_memory() failed", exc_info=True)
    try:
        from accelerate.state import AcceleratorState

        AcceleratorState._reset_state(reset_partial_state=False)
    except Exception:  # noqa: BLE001
        logger.warning("AcceleratorState reset failed", exc_info=True)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return None


def _is_complete_checkpoint(path: str) -> bool:
    """
    Check that a checkpoint directory holds saved model weights.

    A crash during retraining (e.g. OOM at step 0) leaves behind the empty
    output directory created at trainer startup; treating it as complete
    would skip the iteration on resume and later load a broken checkpoint.
    """
    if not os.path.isdir(path):
        return False
    names = os.listdir(path)
    return any(
        name == "model.safetensors"
        or name == "pytorch_model.bin"
        or name.startswith("model-")
        or name.startswith("pytorch_model-")
        for name in names
    )


def _find_resume_point(output_base_dir: str, experiment_name: str):
    """
    Locate the newest completed iteration checkpoint and its monitoring rows.

    Args:
        output_base_dir: Directory holding ``<experiment>_iter<N>`` checkpoints.
        experiment_name: Experiment prefix.

    Returns:
        Tuple ``(next_iteration, rows)`` or ``None`` when nothing can be resumed.
    """
    summary_path = os.path.join(output_base_dir, f"{experiment_name}_summary.json")
    rows: List[Dict] = []
    last_iteration = 0
    if os.path.exists(summary_path):
        try:
            with open(summary_path, "r", encoding="utf-8") as handle:
                data = json.load(handle)
            rows = list(data.get("rows", []))
            for row in rows:
                tag = str(row.get("tag", ""))
                if tag.startswith("iter"):
                    try:
                        last_iteration = max(last_iteration, int(tag[4:]))
                    except ValueError:
                        continue
        except (json.JSONDecodeError, OSError):
            logger.warning("Could not parse existing summary at %s", summary_path)

    pattern = re.compile(rf"^{re.escape(experiment_name)}_iter(\d+)$")
    if os.path.isdir(output_base_dir):
        for name in sorted(os.listdir(output_base_dir)):
            match = pattern.match(name)
            if match and _is_complete_checkpoint(
                os.path.join(output_base_dir, name)
            ):
                last_iteration = max(last_iteration, int(match.group(1)))

    if last_iteration == 0:
        return None
    return last_iteration + 1, rows


class SelfTraining:
    """
    Stage III: iterative self-training driven by execution feedback.

    Example:
        >>> reasoner = StructuredReasoning("models/stage1")               # doctest: +SKIP
        >>> trainer = SelfTraining("models/stage1", reasoner)             # doctest: +SKIP
        >>> trainer.run_self_training(tasks, mono_data, num_iterations=5) # doctest: +SKIP
    """

    def __init__(
        self,
        base_model_path: str,
        structured_reasoning_module: StructuredReasoning,
        device: Optional[str] = None,
        t_low: float = 0.2,
        t_high: float = 0.8,
        k_exploration: int = 5,
        t_max_repair: int = 3,
        max_new_tokens: int = 1600,
        seed: int = 42,
        reconstruct_rationale: bool = True,
        retrain_from_base: bool = True,
    ):
        """
        Args:
            base_model_path: Base model M0 (output of Stage I).  Every iteration
                retrains from this checkpoint.
            structured_reasoning_module: Translator used to sample candidates;
                its weights are swapped for each iteration's checkpoint.
            device: Torch device; defaults to CUDA when available.
            t_low: Temperature of the direct attempt.
            t_high: Temperature of diversified exploration.
            k_exploration: Number of high-temperature candidates.
            t_max_repair: Maximum number of error-feedback repair rounds.
            max_new_tokens: Generation budget for every attempt.
            seed: Seed for replay sampling.
        """
        self.base_model_path = base_model_path
        self.reasoning_module = structured_reasoning_module
        self.device = resolve_device(
            device or getattr(structured_reasoning_module, "device", None)
        )
        self.t_low = t_low
        self.t_high = t_high
        self.k_exploration = k_exploration
        self.t_max_repair = t_max_repair
        self.max_new_tokens = max_new_tokens
        self.seed = seed
        self.reconstruct_rationale = reconstruct_rationale
        self.retrain_from_base = retrain_from_base

        self.training_data: List[Dict] = []
        self.history: List[Dict] = []
        self._rejected_incomplete = 0
        self._reset_cost_counters()

    # ------------------------------------------------------------------
    # Cost accounting (generation/verification effort per iteration)
    # ------------------------------------------------------------------
    def _reset_cost_counters(self) -> None:
        """Zero the per-iteration generation/verification counters."""
        self._generation_calls = 0
        self._generation_sequences = 0
        self._generation_seconds = 0.0
        self._verification_calls = 0
        self._verification_seconds = 0.0

    # ------------------------------------------------------------------
    # Verification
    # ------------------------------------------------------------------
    def verify_translation(
        self,
        java_code: str,
        test_cases=None,
        task: Optional[Dict] = None,
    ) -> Tuple[bool, Optional[str]]:
        """
        Verify a candidate by real compilation and unit-test execution.

        Args:
            java_code: Candidate Java source.
            test_cases: Test-case list, or a list of test-case lists (style
                variants).  Ignored when ``task`` is supplied.
            task: Optional full task; when given, ``java_test`` harnesses and
                style variants are honoured.

        Returns:
            Tuple ``(success, feedback)``; ``feedback`` is ``None`` on success and
            the compiler/test message otherwise.
        """
        if task is not None:
            start = time.perf_counter()
            result: JavaTestResult = verify_java_prediction(java_code, task)
            self._verification_seconds += time.perf_counter() - start
            self._verification_calls += 1
        else:
            variants = list(test_cases or [])
            if variants and isinstance(variants[0], dict):
                variants = [variants]
            start = time.perf_counter()
            result = verify_java_prediction(java_code, {"variants": variants})
            self._verification_seconds += time.perf_counter() - start
            self._verification_calls += 1
        return result.success, None if result.success else result.short_message()

    # ------------------------------------------------------------------
    # Generation helpers
    # ------------------------------------------------------------------
    def _translate(
        self,
        source_code: str,
        temperature: float,
        num_return_sequences: int = 1,
    ) -> List[Dict[str, str]]:
        """
        Sample translations at a given temperature.

        Args:
            source_code: Python program.
            temperature: Sampling temperature.
            num_return_sequences: Independent candidates to draw.

        Returns:
            One parsed result per sampled sequence.
        """
        start = time.perf_counter()
        results = self.reasoning_module._generate(
            [source_code],
            max_length=self.max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            num_return_sequences=num_return_sequences,
        )
        self._generation_seconds += time.perf_counter() - start
        self._generation_calls += 1
        self._generation_sequences += num_return_sequences
        first = results[0]
        if num_return_sequences > 1:
            return list(first.get("samples", [first]))
        return [first]

    def _generate_from_prompt(self, prompt: str) -> str:
        """
        Generate raw text from an arbitrary prompt.

        Args:
            prompt: Fully rendered instruction (repair or reconstruction).

        Returns:
            Decoded completion with the prompt removed.
        """
        tokenizer = self.reasoning_module.tokenizer
        model = self.reasoning_module.model
        if getattr(self.reasoning_module, "use_chat_template", False):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
        max_model_len = getattr(self.reasoning_module, "max_model_len", 4096)
        encoded = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=max(64, max_model_len - self.max_new_tokens),
        ).to(self.device)

        do_sample = self.t_low > 0
        generation_kwargs = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": do_sample,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if do_sample:
            generation_kwargs["temperature"] = max(self.t_low, 1e-5)
            generation_kwargs["top_p"] = 0.95

        with torch.no_grad():
            start = time.perf_counter()
            generated = model.generate(**encoded, **generation_kwargs)
            self._generation_seconds += time.perf_counter() - start
            self._generation_calls += 1
            self._generation_sequences += 1
        new_tokens = generated[0][encoded["input_ids"].shape[1]:]
        return tokenizer.decode(new_tokens, skip_special_tokens=True)

    # ------------------------------------------------------------------
    # Hierarchical sampling
    # ------------------------------------------------------------------
    def direct_attempt(self, task: Dict) -> Optional[Dict[str, str]]:
        """
        Low-temperature direct attempt for one task.

        Args:
            task: Task with ``source_code`` and test information.

        Returns:
            The parsed result when it passes verification, else ``None``.
        """
        for candidate in self._translate(task["source_code"], self.t_low):
            if not candidate.get("target_code", "").strip():
                continue
            success, _ = self.verify_translation(
                candidate["target_code"], task.get("test_cases", []), task=task
            )
            if success:
                return candidate
        return None

    def diversified_exploration(self, task: Dict) -> Optional[Dict[str, str]]:
        """
        High-temperature exploration with ``k_exploration`` candidates.

        Args:
            task: Task with ``source_code`` and test information.

        Returns:
            The first verified candidate, or ``None`` when all fail.
        """
        candidates = self._translate(
            task["source_code"], self.t_high, num_return_sequences=self.k_exploration
        )
        for index, candidate in enumerate(candidates):
            if not candidate.get("target_code", "").strip():
                continue
            success, _ = self.verify_translation(
                candidate["target_code"], task.get("test_cases", []), task=task
            )
            if success:
                logger.debug("Exploration solved the task with candidate %d", index + 1)
                return candidate
        return None

    def iterative_repair(
        self,
        task: Dict,
        initial_code: str,
    ) -> Optional[Dict[str, str]]:
        """
        Repair a failing candidate using execution feedback.

        Args:
            task: Task with ``source_code`` and test information.
            initial_code: The failing Java candidate.

        Returns:
            A result dict with ``target_code``/``r_exec``/``r_plan`` when a repair
            passes verification, else ``None`` after ``t_max_repair`` rounds.
        """
        current_code = initial_code
        current_reason = ""
        current_plan = ""
        for round_index in range(self.t_max_repair):
            if not current_code.strip():
                return None
            success, feedback = self.verify_translation(
                current_code, task.get("test_cases", []), task=task
            )
            if success:
                return {
                    "target_code": current_code,
                    "r_exec": current_reason,
                    "r_plan": current_plan,
                }

            logger.debug(
                "Repair round %d/%d feedback: %s",
                round_index + 1,
                self.t_max_repair,
                (feedback or "")[:160].replace("\n", " "),
            )
            prompt = build_repair_prompt(task["source_code"], current_code, feedback or "")
            repaired = self._generate_from_prompt(prompt)
            parsed = parse_structured_output(repaired)
            current_reason = parsed.get("r_exec", "")
            current_plan = parsed.get("r_plan", "")
            next_code = parsed.get("target_code") or repaired
            if not next_code.strip():
                break
            current_code = next_code

        success, _ = self.verify_translation(
            current_code, task.get("test_cases", []), task=task
        )
        if success and current_code.strip():
            return {
                "target_code": current_code,
                "r_exec": current_reason,
                "r_plan": current_plan,
            }
        return None

    # ------------------------------------------------------------------
    # Rationale reconstruction and sample construction
    # ------------------------------------------------------------------
    def rationale_reconstruction(self, source_code: str, verified_code: str) -> Dict[str, str]:
        """
        Regenerate the reasoning trace conditioned on the verified Java code.

        Args:
            source_code: Python program.
            verified_code: Java code that passed all tests.

        Returns:
            Dictionary with ``r_exec``, ``r_plan`` and ``target_code``; the code is
            always ``verified_code`` so the supervision matches the verified
            program rather than a drifted attempt.
        """
        prompt = build_reconstruction_prompt(source_code, verified_code)
        reasoning = self._generate_from_prompt(prompt)
        parsed = parse_structured_output(reasoning)
        parsed["target_code"] = verified_code
        return parsed

    @staticmethod
    def make_training_sample(
        task_id: str,
        source_code: str,
        r_exec: str,
        r_plan: str,
        target_code: str,
        origin: str,
    ) -> Dict:
        """
        Build a Stage III training sample in the unified schema.

        Args:
            task_id: Task identifier.
            source_code: Python program (the only model input).
            r_exec: Execution-semantics reasoning.
            r_plan: Translation-plan reasoning.
            target_code: Verified Java implementation.
            origin: Which mechanism produced the sample.

        Returns:
            Sample dictionary with ``prompt`` and ``completion`` already rendered,
            so the Trainer never has to guess the format.
        """
        # A direct-attempt candidate can carry an empty reasoning trace when the
        # model jumped straight to code.  Training on empty blocks would teach the
        # model to skip the reasoning steps, so substitute a minimal rationale:
        # the verified code is kept, only the trace is generic.
        r_exec = (r_exec or "").strip() or DEFAULT_R_EXEC
        r_plan = (r_plan or "").strip() or DEFAULT_R_PLAN
        return {
            "id": task_id,
            "source_code": source_code,
            "r_exec": r_exec,
            "r_plan": r_plan,
            "target_code": target_code,
            "origin": origin,
            "prompt": build_translation_prompt(source_code),
            "completion": format_reasoning_target(r_exec, r_plan, target_code),
        }

    def _fallback_reasoning(self, source_code: str) -> Tuple[str, str]:
        """
        Produce reasoning text when reconstruction is unavailable or malformed.

        Args:
            source_code: Python program (unused; kept for signature clarity).

        Returns:
            Tuple ``(r_exec, r_plan)`` that is guaranteed non-empty, so every
            training target contains all three steps.
        """
        return DEFAULT_R_EXEC, DEFAULT_R_PLAN

    def _add_hard_sample(
        self,
        task_id: str,
        source_code: str,
        verified_code: str,
        origin: str,
        sampled_reasoning: Optional[Dict[str, str]] = None,
    ) -> Dict:
        """
        Reconstruct the rationale of a hard sample and build its training record.

        Args:
            task_id: Task identifier.
            source_code: Python program.
            verified_code: Java code that passed verification.
            origin: Mechanism that produced the verified code.

        Returns:
            The training sample.
        """
        if self.reconstruct_rationale:
            reconstructed = self.rationale_reconstruction(source_code, verified_code)
        else:
            reconstructed = sampled_reasoning or {}
        if not is_complete_reasoning(reconstructed):
            self._rejected_incomplete += 1
            logger.debug(
                "Reconstruction incomplete for %s; falling back to a generic rationale",
                task_id,
            )
            r_exec, r_plan = self._fallback_reasoning(source_code)
            # Careful: keep the verified code, only the rationale is generic.
            return self.make_training_sample(
                task_id, source_code, r_exec, r_plan, verified_code, origin
            )
        return self.make_training_sample(
            task_id,
            source_code,
            reconstructed["r_exec"],
            reconstructed["r_plan"],
            verified_code,
            origin,
        )

    # ------------------------------------------------------------------
    # One iteration
    # ------------------------------------------------------------------
    def run_iteration(
        self,
        unlabeled_tasks: Sequence[Dict],
        iteration: int,
        checkpoint_path: Optional[str] = None,
        resume_sampling: bool = False,
    ) -> IterationStats:
        """
        Sample, verify and collect training samples for one iteration.

        Args:
            unlabeled_tasks: Tasks with ``source_code`` and test information.
            iteration: 1-based iteration number.
            checkpoint_path: Optional JSON file used to persist sampling
                progress every 25 tasks, so a crash during a multi-hour
                sampling round does not discard the whole shard.
            resume_sampling: When True and ``checkpoint_path`` holds a state
                for this iteration, skip the tasks already processed (matched
                by task id, so a slightly different task pool after restart
                still resumes) and restore the collected samples and counters.
                Note the RNG stream is not replayed, so post-resume samples
                differ from an uninterrupted run; the method is unchanged.

        Returns:
            Statistics for this iteration.
        """
        stats = IterationStats(iteration=iteration, tasks=len(unlabeled_tasks))
        # Reseed before every sampling round: the high-temperature exploration
        # draws from the global torch RNG, and without a fixed per-iteration
        # seed the sampling trajectory is not reproducible across runs.
        from semtrans.utils.seed_utils import set_global_seed

        set_global_seed(self.seed + iteration)
        self._reset_cost_counters()
        logger.info("Iteration %d: sampling %d tasks", iteration, len(unlabeled_tasks))

        samples_base = len(self.training_data)
        processed_ids: List[str] = []
        unsolved_ids: List[str] = []
        if resume_sampling and checkpoint_path and os.path.exists(checkpoint_path):
            processed_ids, unsolved_ids = self._restore_sampling_checkpoint(
                checkpoint_path, iteration, unlabeled_tasks, stats
            )
        elif checkpoint_path and os.path.exists(checkpoint_path):
            # Stale state from an aborted attempt the caller chose not to
            # resume; never mix it into a fresh run.
            os.remove(checkpoint_path)
        skip_ids = set(processed_ids)

        for index, task in enumerate(unlabeled_tasks):
            task_id = str(task.get("id", f"task_{index}"))
            if task_id in skip_ids:
                continue
            # Checkpoint at the top of the loop so it fires on every outcome
            # branch (the success paths below all ``continue``).
            if checkpoint_path and index > 0 and index % 25 == 0:
                self._write_sampling_checkpoint(
                    checkpoint_path,
                    iteration,
                    len(unlabeled_tasks),
                    stats,
                    samples_base,
                    processed_ids,
                    unsolved_ids,
                )
            if index == 0 or (index + 1) % 10 == 0:
                logger.info("  task %d/%d", index + 1, len(unlabeled_tasks))
            source_code = task["source_code"]

            direct = self.direct_attempt(task)
            if direct is not None:
                stats.solved_direct += 1
                self.training_data.append(
                    self.make_training_sample(
                        task_id,
                        source_code,
                        direct.get("r_exec", ""),
                        direct.get("r_plan", ""),
                        direct["target_code"],
                        ORIGIN_DIRECT,
                    )
                )
                processed_ids.append(task_id)
                continue

            explored = self.diversified_exploration(task)
            if explored is not None:
                stats.solved_exploration += 1
                stats.reconstructions += int(self.reconstruct_rationale)
                self.training_data.append(
                    self._add_hard_sample(
                        task_id,
                        source_code,
                        explored["target_code"],
                        ORIGIN_EXPLORATION,
                        sampled_reasoning=explored,
                    )
                )
                processed_ids.append(task_id)
                continue

            first = self._translate(source_code, self.t_low)
            initial_code = first[0].get("target_code", "") if first else ""
            repaired = self.iterative_repair(task, initial_code)
            if repaired is not None:
                stats.solved_repair += 1
                stats.reconstructions += int(self.reconstruct_rationale)
                self.training_data.append(
                    self._add_hard_sample(
                        task_id,
                        source_code,
                        repaired["target_code"],
                        ORIGIN_REPAIR,
                        sampled_reasoning=repaired,
                    )
                )
                processed_ids.append(task_id)
                continue

            stats.unsolved += 1
            processed_ids.append(task_id)
            unsolved_ids.append(task_id)

        stats.cumulative_samples = len(self.training_data)
        stats.rejected_incomplete_reasoning = self._rejected_incomplete
        self._rejected_incomplete = 0
        stats.generation_calls = self._generation_calls
        stats.generation_sequences = self._generation_sequences
        stats.generation_seconds = self._generation_seconds
        stats.verification_calls = self._verification_calls
        stats.verification_seconds = self._verification_seconds
        if checkpoint_path:
            self._write_sampling_checkpoint(
                checkpoint_path,
                iteration,
                len(unlabeled_tasks),
                stats,
                samples_base,
                processed_ids,
                unsolved_ids,
            )
        logger.info("Iteration %d stats: %s", iteration, json.dumps(stats.as_dict()))
        self.history.append(stats.as_dict())
        return stats

    def _restore_cumulative_samples(
        self, output_base_dir: str, experiment_name: str, upto_iteration: int
    ) -> int:
        """
        Rebuild the cumulative training set from sampling checkpoints.

        Args:
            output_base_dir: Directory holding the sampling checkpoint files.
            experiment_name: Experiment prefix used in the file names.
            upto_iteration: Restore samples from iterations ``1..upto-1``.

        Returns:
            Number of restored samples.
        """
        total = 0
        for iteration in range(1, upto_iteration):
            pattern = os.path.join(
                output_base_dir,
                f"{experiment_name}_sampling_ckpt_iter{iteration}_rank*.json",
            )
            files = sorted(glob.glob(pattern))
            if not files:
                logger.warning(
                    "Resume: no sampling checkpoints found for iteration %d; "
                    "the cumulative training set is incomplete",
                    iteration,
                )
                continue
            for path in files:
                try:
                    with open(path, "r", encoding="utf-8") as handle:
                        state = json.load(handle)
                except (OSError, json.JSONDecodeError):
                    logger.warning("Resume: unreadable checkpoint %s", path)
                    continue
                if int(state.get("shard_done", 0)) < int(state.get("shard_size", 0)):
                    logger.warning(
                        "Resume: checkpoint %s covers only %s/%s tasks",
                        path,
                        state.get("shard_done"),
                        state.get("shard_size"),
                    )
                samples = list(state.get("samples", []))
                self.training_data.extend(samples)
                total += len(samples)
        return total

    def _write_sampling_checkpoint(
        self,
        path: str,
        iteration: int,
        shard_size: int,
        stats: IterationStats,
        samples_base: int,
        processed_ids: List[str],
        unsolved_ids: List[str],
    ) -> None:
        """Atomically persist sampling progress for crash recovery."""
        state = {
            "iteration": iteration,
            "shard_size": shard_size,
            "shard_done": len(processed_ids),
            "processed_ids": processed_ids,
            "unsolved_ids": unsolved_ids,
            "samples": self.training_data[samples_base:],
            "solved_direct": stats.solved_direct,
            "solved_exploration": stats.solved_exploration,
            "solved_repair": stats.solved_repair,
            "unsolved": stats.unsolved,
            "reconstructions": stats.reconstructions,
            "rejected_incomplete_reasoning": self._rejected_incomplete,
            "counters": {
                "generation_calls": self._generation_calls,
                "generation_sequences": self._generation_sequences,
                "generation_seconds": self._generation_seconds,
                "verification_calls": self._verification_calls,
                "verification_seconds": self._verification_seconds,
            },
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        tmp_path = f"{path}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as handle:
            json.dump(state, handle)
        os.replace(tmp_path, path)

    def _restore_sampling_checkpoint(
        self,
        path: str,
        iteration: int,
        unlabeled_tasks: Sequence[Dict],
        stats: IterationStats,
    ) -> Tuple[List[str], List[str]]:
        """
        Restore sampling progress; returns ``(processed_ids, unsolved_ids)``.

        Tasks are matched by id rather than shard position, because the task
        pool is rebuilt on every start and reference-validation timeouts make
        it slightly nondeterministic -- a positional resume would silently
        skip or duplicate tasks whenever the pool drifts. Counters are scaled
        by the fraction of previously processed tasks that remain in this
        shard, so cost accounting is exact without pool drift and approximate
        (documented) with it.
        """
        try:
            with open(path, "r", encoding="utf-8") as handle:
                state = json.load(handle)
        except (OSError, json.JSONDecodeError):
            logger.warning("Ignoring unreadable sampling checkpoint %s", path)
            return [], []
        if state.get("iteration") != iteration:
            logger.warning(
                "Ignoring stale sampling checkpoint %s (iteration=%s)",
                path,
                state.get("iteration"),
            )
            return [], []
        shard_ids = {
            str(task.get("id", f"task_{i}"))
            for i, task in enumerate(unlabeled_tasks)
        }
        samples_all = list(state.get("samples", []))
        processed = state.get("processed_ids")
        if processed is None:
            # Older checkpoints recorded no task ids; the solved tasks are
            # known from their samples but unsolved ones must be re-sampled.
            processed = [str(sample.get("id", "")) for sample in samples_all]
            logger.warning(
                "Checkpoint %s has no processed_ids (older format); unsolved "
                "tasks from the previous attempt will be re-sampled",
                path,
            )
        processed = [str(task_id) for task_id in processed]
        unsolved = [str(task_id) for task_id in state.get("unsolved_ids", [])]
        processed_total = max(1, len(processed))
        in_shard = [task_id for task_id in processed if task_id in shard_ids]
        ratio = len(in_shard) / processed_total
        samples = [
            sample
            for sample in samples_all
            if str(sample.get("id", "")) in shard_ids
        ]
        self.training_data.extend(samples)
        stats.solved_direct = sum(
            1 for sample in samples if sample.get("origin") == ORIGIN_DIRECT
        )
        stats.solved_exploration = sum(
            1 for sample in samples if sample.get("origin") == ORIGIN_EXPLORATION
        )
        stats.solved_repair = sum(
            1 for sample in samples if sample.get("origin") == ORIGIN_REPAIR
        )
        stats.reconstructions = (stats.solved_exploration + stats.solved_repair) * int(
            self.reconstruct_rationale
        )
        unsolved_in_shard = [task_id for task_id in unsolved if task_id in shard_ids]
        stats.unsolved = len(unsolved_in_shard)
        self._rejected_incomplete = int(
            int(state.get("rejected_incomplete_reasoning", 0)) * ratio
        )
        counters = state.get("counters", {})
        self._generation_calls = int(int(counters.get("generation_calls", 0)) * ratio)
        self._generation_sequences = int(
            int(counters.get("generation_sequences", 0)) * ratio
        )
        self._generation_seconds = float(counters.get("generation_seconds", 0.0)) * ratio
        self._verification_calls = int(
            int(counters.get("verification_calls", 0)) * ratio
        )
        self._verification_seconds = float(
            counters.get("verification_seconds", 0.0)
        ) * ratio
        logger.info(
            "Resuming iteration %d sampling: skipping %d/%d tasks from %s "
            "(%d samples restored, %d drifted out of this shard)",
            iteration,
            len(in_shard),
            len(unlabeled_tasks),
            path,
            len(samples),
            len(processed) - len(in_shard),
        )
        return in_shard, unsolved_in_shard

    def prepare_training_data(self) -> List[Dict]:
        """
        Return the accumulated training samples in the unified schema.

        Returns:
            Copy of the cumulative translation training set.
        """
        return list(self.training_data)

    # ------------------------------------------------------------------
    # Replay and training
    # ------------------------------------------------------------------
    def prepare_replay_data(
        self,
        mono_data: Sequence[Dict],
        ratio: float = 0.1,
        rng: Optional[random.Random] = None,
    ) -> List[Dict]:
        """
        Format Stage I replay samples and size them to ``ratio`` of the mix.

        Args:
            mono_data: Raw PyX records or already-formatted replay samples.
            ratio: Target replay fraction of the combined training set.
            rng: Random source; defaults to a seeded instance.

        Returns:
            Replay samples with ``prompt``/``completion`` ready for tokenization.
        """
        if ratio < 0 or ratio >= 1:
            raise ValueError("replay ratio must be in [0, 1)")
        rng = rng or random.Random(self.seed)
        pool = list(mono_data)
        if not pool:
            logger.warning("No replay pool supplied; skipping experience replay")
            return []

        if "prompt" in pool[0] and "completion" in pool[0]:
            formatted = [dict(sample, origin=ORIGIN_REPLAY) for sample in pool]
        else:
            formatted = [
                {
                    "id": sample["id"],
                    "task_type": sample["task_type"],
                    "prompt": sample["prompt"],
                    "completion": sample["completion"],
                    "origin": ORIGIN_REPLAY,
                }
                for sample in build_stage1_samples(pool, lambda_weight=1.0)
            ]

        translation_count = len(self.training_data)
        wanted = 0
        if ratio > 0 and formatted and translation_count > 0:
            # Solve replay / (translation + replay) = ratio, rounding *up* so a
            # small smoke-scale dataset still sees at least one replay sample
            # whenever the mix would otherwise be non-empty.
            import math as _math

            wanted = int(_math.ceil(ratio * translation_count / max(1e-9, 1.0 - ratio)))
            wanted = max(wanted, 1)
            wanted = min(wanted, len(formatted))
        sampled = rng.sample(formatted, wanted) if wanted else []
        logger.info(
            "Replay: %d translation samples -> %d replay samples (target ratio %.2f)",
            translation_count,
            len(sampled),
            ratio,
        )
        return sampled

    def train_model(
        self,
        training_data: Sequence[Dict],
        output_dir: str,
        num_epochs: int = 1,
        batch_size: int = 2,
        gradient_accumulation_steps: int = 32,
        learning_rate: float = 1e-5,
        max_length: int = 4096,
        warmup_ratio: float = 0.03,
        weight_decay: float = 0.01,
        save_steps: int = 500,
        max_steps: int = -1,
        logging_steps: int = 5,
        gradient_checkpointing: bool = False,
        deepspeed: Optional[str] = None,
        seed: int = 42,
        use_chat_template: Optional[bool] = None,
        initial_model_path: Optional[str] = None,
    ) -> Trainer:
        """
        Train from the selected initialization checkpoint on the accumulated data.

        Args:
            training_data: Samples with ``prompt`` and ``completion``.
            output_dir: Checkpoint destination.
            num_epochs: Number of epochs.
            batch_size: Per-device micro batch size.
            gradient_accumulation_steps: Accumulation steps.
            learning_rate: Peak learning rate.
            max_length: Maximum sequence length.
            warmup_ratio: Linear warm-up fraction.
            weight_decay: AdamW weight decay.
            save_steps: Checkpoint interval.
            max_steps: Cap on optimizer steps (``-1`` = derive from epochs).
            logging_steps: Logging interval.
            gradient_checkpointing: Enable activation checkpointing (needed for
                full-parameter training under DDP, where gradient buckets add
                on top of weights + AdamW states).
            seed: Training seed.
            use_chat_template: Override chat-template detection.
            initial_model_path: Initialization checkpoint; defaults to M0.

        Returns:
            The fitted ``Trainer``.

        Raises:
            ValueError: When ``training_data`` is empty or samples lack
                ``prompt``/``completion``.
        """
        if not training_data:
            raise ValueError("refusing to train on an empty dataset")
        missing = [
            index
            for index, sample in enumerate(training_data)
            if "prompt" not in sample or "completion" not in sample
        ]
        if missing:
            raise ValueError(
                f"{len(missing)} training samples lack prompt/completion "
                f"(e.g. index {missing[0]})"
            )

        tokenizer = load_tokenizer(self.base_model_path, padding_side="right")
        if use_chat_template is None:
            use_chat_template = has_chat_template(tokenizer)

        initial_model_path = initial_model_path or self.base_model_path
        logger.info("Loading training initialization checkpoint: %s", initial_model_path)
        model = load_model(
            initial_model_path,
            device=self.device,
            dtype=resolve_dtype(None, self.device),
            for_training=True,
        )

        dataset = make_lm_dataset(
            training_data,
            tokenizer,
            max_length=max_length,
            use_chat_template=use_chat_template,
        )
        collator = DataCollatorForCausalLM(tokenizer)
        bf16 = resolve_dtype(None, self.device) == torch.bfloat16

        training_args = TrainingArguments(
            output_dir=output_dir,
            num_train_epochs=num_epochs,
            max_steps=max_steps,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            learning_rate=learning_rate,
            lr_scheduler_type="cosine",
            warmup_ratio=warmup_ratio,
            weight_decay=weight_decay,
            optim="adamw_torch",
            max_grad_norm=1.0,
            bf16=bf16,
            fp16=(not bf16) and self.device.startswith("cuda"),
            logging_steps=logging_steps,
            save_strategy="no",
            eval_strategy="no",
            report_to="none",
            seed=seed,
            data_seed=seed,
            remove_unused_columns=False,
            gradient_checkpointing=gradient_checkpointing,
            deepspeed=deepspeed,
        )
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            data_collator=collator,
            processing_class=tokenizer,
        )
        logger.info(
            "Stage III training: %d samples, %d epochs, lr=%g, batch=%dx%d",
            len(training_data),
            num_epochs,
            learning_rate,
            batch_size,
            gradient_accumulation_steps,
        )
        trainer.train()
        if trainer.is_world_process_zero():
            trainer.save_model(output_dir)
            tokenizer.save_pretrained(output_dir)
        logger.info("Iteration checkpoint saved to %s", output_dir)
        return trainer

    # ------------------------------------------------------------------
    # Monitoring and the full loop
    # ------------------------------------------------------------------
    def _previous_iteration_checkpoint(
        self,
        output_base_dir: str,
        experiment_name: str,
        start_iteration: int,
    ) -> str:
        """
        Return the checkpoint that iteration ``start_iteration`` should sample with.

        Args:
            output_base_dir: Root directory of the iteration checkpoints.
            experiment_name: Experiment prefix.
            start_iteration: Iteration about to run.

        Returns:
            Path to ``<experiment>_iter<start-1>`` when it exists, else M0.
        """
        if start_iteration <= 1:
            return self.base_model_path
        previous = os.path.join(
            output_base_dir, f"{experiment_name}_iter{start_iteration - 1}"
        )
        if _is_complete_checkpoint(previous):
            return previous
        logger.warning(
            "Checkpoint %s from the previous iteration is missing or incomplete;"
            " sampling with M0",
            previous,
        )
        return self.base_model_path

    def _load_reasoning_model(self, model_path: str, temperature: float) -> None:
        """
        Swap the reasoning module's weights for the given checkpoint.

        Args:
            model_path: Checkpoint to load.
            temperature: Temperature to set on the module.
        """
        module = self.reasoning_module
        current = getattr(module, "model_path", None)
        module.temperature = temperature
        if current == model_path and getattr(module, "model", None) is not None:
            module.model.eval()
            return
        module.model_path = model_path
        module.tokenizer = load_tokenizer(model_path, padding_side="left")
        module.model = load_model(
            model_path, device=self.device, dtype=resolve_dtype(None, self.device)
        )
        module.model.eval()
        if hasattr(module, "use_chat_template"):
            module.use_chat_template = has_chat_template(module.tokenizer)

    def _unload_reasoning_model(self) -> None:
        """
        Drop the resident sampling model so retraining can use the GPU.

        Full-parameter training needs weights, gradients and AdamW states on
        top of the sampling copy; keeping M_{i-1} resident during retraining
        OOMs a single card at the 7B scale.
        """
        module = self.reasoning_module
        module.model = None
        module.model_path = None
        if self.device.startswith("cuda"):
            torch.cuda.empty_cache()

    def evaluate_checkpoint(
        self,
        model_path: str,
        tasks: Sequence[Dict],
        tag: str = "",
        temperature: float = 0.0,
    ) -> Dict:
        """
        Greedily translate and verify a monitoring subset.

        Args:
            model_path: Checkpoint to evaluate.
            tasks: Tasks to evaluate on.
            tag: Label for the resulting row.
            temperature: Sampling temperature (0 = greedy, as in the paper).

        Returns:
            Row dictionary with ``tag``, ``passed``, ``total``, ``ca@1`` and the
            per-task predictions.
        """
        self._load_reasoning_model(model_path, temperature=temperature)
        predictions = [
            self.reasoning_module._generate(
                [task["source_code"]],
                max_length=self.max_new_tokens,
                temperature=temperature,
                do_sample=temperature > 0,
            )[0].get("target_code", "")
            for task in tasks
        ]
        metrics = evaluate_translation(predictions, list(tasks))
        row = {
            "tag": tag,
            "model": model_path,
            "total": metrics["total"],
            "passed": metrics["passed"],
            "ca@1": metrics["ca@1"],
            "error_distribution": metrics["error_distribution"],
            "predictions": [
                {
                    "id": task.get("id", ""),
                    "prediction": prediction,
                    "passed": metric["passed"],
                    "error_type": metric["error_type"],
                }
                for task, prediction, metric in zip(
                    tasks, predictions, metrics["per_task"]
                )
            ],
        }
        logger.info(
            "Monitoring [%s]: %d/%d passed (CA@1=%.3f)",
            tag,
            row["passed"],
            row["total"],
            row["ca@1"],
        )
        return row

    def _evaluate_monitored(
        self,
        model_path: str,
        pool: Sequence[Dict],
        tag: str,
    ) -> Dict:
        """
        Evaluate ``pool`` with per-rank sharding and merge the partial rows.

        Single-process behaviour is identical to :meth:`evaluate_checkpoint`;
        under distributed sampling each rank evaluates its shard and the rows
        are combined so every rank ends up with the same global row.
        """
        world_size, rank = _distributed_context()
        row = self.evaluate_checkpoint(model_path, _shard(pool, rank, world_size), tag=tag)
        if world_size == 1:
            return row
        rows = _all_gather_object(row)
        error_distribution: Dict[str, int] = {}
        for peer in rows:
            for key, value in (peer.get("error_distribution") or {}).items():
                error_distribution[key] = error_distribution.get(key, 0) + value
        merged = {
            "tag": tag,
            "model": model_path,
            "total": sum(peer["total"] for peer in rows),
            "passed": sum(peer["passed"] for peer in rows),
            "error_distribution": error_distribution,
            "predictions": [pred for peer in rows for pred in peer["predictions"]],
        }
        merged["ca@1"] = merged["passed"] / merged["total"] if merged["total"] else 0.0
        logger.info(
            "Monitoring [%s] (merged): %d/%d passed (CA@1=%.3f)",
            tag,
            merged["passed"],
            merged["total"],
            merged["ca@1"],
        )
        return merged

    def run_self_training(
        self,
        unlabeled_tasks: Sequence[Dict],
        mono_data: Sequence[Dict],
        num_iterations: int = 5,
        output_base_dir: str = "./self_training",
        experiment_name: str = "semtrans",
        replay_ratio: float = 0.1,
        start_iteration: int = 1,
        train_kwargs: Optional[Dict] = None,
        heldout_tasks: Optional[Sequence[Dict]] = None,
        heldout_size: int = 5,
        monitor_before_first_iteration: bool = True,
        resume: bool = False,
    ) -> Tuple[List[Dict], List[Dict]]:
        """
        Run the full iterative self-training loop.

        Args:
            unlabeled_tasks: The unlabeled task pool U.
            mono_data: Stage I corpus used for experience replay.
            num_iterations: Total number of iterations (absolute count).
            output_base_dir: Root directory for per-iteration checkpoints.
            experiment_name: Name used for the JSON summaries.
            replay_ratio: Replay fraction of each training mix (paper: 0.1).
            start_iteration: First iteration to run (for resuming).
            train_kwargs: Extra keyword arguments forwarded to
                :meth:`train_model`.
            heldout_tasks: Disjoint tasks used for monitoring.  Defaults to the
                first ``heldout_size`` tasks of ``unlabeled_tasks`` -- pass a
                disjoint set, otherwise monitoring overlaps with training.
            heldout_size: Size of the automatic monitoring subset.
            monitor_before_first_iteration: Evaluate M0 on the monitoring subset
                first, giving a real baseline number to compare against.
            resume: Continue from the newest completed ``*_iterN`` checkpoint
                found under ``output_base_dir``, reusing its summary rows.

        Returns:
            Tuple ``(monitoring_rows, training_data)``.
        """
        os.makedirs(output_base_dir, exist_ok=True)
        train_kwargs = dict(train_kwargs or {})
        rng = random.Random(self.seed)
        world_size, rank = _distributed_context()
        from semtrans.utils import run_metadata as _meta

        loop_start = time.perf_counter()
        started_at = _meta.utc_now()

        monitor_pool = list(heldout_tasks or [])
        training_ids = {str(task.get("id", "")) for task in unlabeled_tasks}
        monitor_ids = {str(task.get("id", "")) for task in monitor_pool}
        if monitor_ids & training_ids:
            raise ValueError("monitoring tasks overlap with the self-training pool")
        rows: List[Dict] = []

        if resume:
            found = _find_resume_point(output_base_dir, experiment_name)
            if found is not None:
                start_iteration, rows = found
                logger.info(
                    "Resuming at iteration %d with %d existing monitoring rows",
                    start_iteration,
                    len(rows),
                )

        if resume and start_iteration > 1:
            # The training set is cumulative across iterations, but the
            # in-memory accumulator starts empty on a fresh process; rebuild it
            # from the per-rank sampling checkpoints of earlier iterations,
            # otherwise a resumed run would silently train on less data than
            # an uninterrupted one.
            restored = self._restore_cumulative_samples(
                output_base_dir, experiment_name, start_iteration
            )
            logger.info(
                "Resume: rebuilt %d cumulative samples from iterations 1..%d",
                restored,
                start_iteration - 1,
            )

        if monitor_before_first_iteration and monitor_pool and not rows:
            rows.append(
                self._evaluate_monitored(self.base_model_path, monitor_pool, tag="M0")
            )

        # Sampling always uses M_{i-1}. Training defaults to M0 but can start
        # from M_{i-1} for the incremental-training ablation.
        sampling_model_path = self._previous_iteration_checkpoint(
            output_base_dir, experiment_name, start_iteration
        )

        trainer = None  # released between iterations via _release_training_engine
        for iteration in range(start_iteration, num_iterations + 1):
            logger.info(
                "\n%s\nITERATION %d/%d\n%s", "=" * 60, iteration, num_iterations, "=" * 60
            )

            logger.info("Sampling with %s", sampling_model_path)
            self._load_reasoning_model(sampling_model_path, temperature=self.t_low)
            # Under torchrun each rank samples an interleaved shard of the task
            # pool; the per-rank samples and statistics are merged afterwards so
            # every rank retrains on the identical, full combined dataset.
            before = len(self.training_data)
            sampling_ckpt = os.path.join(
                output_base_dir,
                f"{experiment_name}_sampling_ckpt_iter{iteration}_rank{rank}.json",
            )
            stats = self.run_iteration(
                _shard(unlabeled_tasks, rank, world_size),
                iteration,
                checkpoint_path=sampling_ckpt,
                resume_sampling=resume,
            )
            new_samples = self.training_data[before:]
            del self.training_data[before:]
            if world_size > 1:
                merged = IterationStats(
                    iteration=iteration, tasks=len(list(unlabeled_tasks))
                )
                for peer_stats, peer_samples in _all_gather_object(
                    (stats, new_samples)
                ):
                    merged.solved_direct += peer_stats.solved_direct
                    merged.solved_exploration += peer_stats.solved_exploration
                    merged.solved_repair += peer_stats.solved_repair
                    merged.unsolved += peer_stats.unsolved
                    merged.reconstructions += peer_stats.reconstructions
                    merged.rejected_incomplete_reasoning += (
                        peer_stats.rejected_incomplete_reasoning
                    )
                    merged.generation_calls += peer_stats.generation_calls
                    merged.generation_sequences += peer_stats.generation_sequences
                    merged.generation_seconds += peer_stats.generation_seconds
                    merged.verification_calls += peer_stats.verification_calls
                    merged.verification_seconds += peer_stats.verification_seconds
                    self.training_data.extend(peer_samples)
                merged.cumulative_samples = len(self.training_data)
                stats = merged
                logger.info(
                    "Iteration %d merged stats: %s", iteration, json.dumps(stats.as_dict())
                )
            else:
                self.training_data.extend(new_samples)

            replay_samples = self.prepare_replay_data(mono_data, ratio=replay_ratio, rng=rng)
            combined = list(self.training_data) + replay_samples
            stats.replay_samples = len(replay_samples)
            stats.training_samples = len(combined)
            stats.unique_cumulative_tasks = len(
                {str(sample.get("id", "")) for sample in self.training_data}
            )
            from semtrans.utils.data_utils import training_sequence_counts

            encoded_counts = training_sequence_counts(
                combined,
                self.reasoning_module.tokenizer,
                max_length=int(train_kwargs.get("max_length", 4096)),
                use_chat_template=bool(train_kwargs.get("use_chat_template", True)),
            )
            stats.training_input_tokens_per_epoch = sum(
                row["input_tokens"] for row in encoded_counts
            )
            stats.training_supervised_tokens_per_epoch = sum(
                row["supervised_tokens"] for row in encoded_counts
            )
            logger.info(
                "Iteration %d training mix: %d translation + %d replay = %d",
                iteration,
                len(self.training_data),
                len(replay_samples),
                len(combined),
            )

            iteration_dir = os.path.join(
                output_base_dir, f"{experiment_name}_iter{iteration}"
            )
            self._unload_reasoning_model()
            if not combined:
                # A weak sampler can solve nothing in an iteration and replay is
                # sized relative to the translation set; skip the retrain instead
                # of crashing, and keep sampling with the previous checkpoint.
                logger.warning(
                    "Iteration %d produced no training samples; skipping retraining",
                    iteration,
                )
                continue
            retrain_start = time.perf_counter()
            initialization = (
                self.base_model_path if self.retrain_from_base else sampling_model_path
            )
            # Release the previous iteration's trainer/ZeRO engine *before*
            # building the new one: dropping the local reference alone is not
            # enough, because Accelerate/DeepSpeed keep the engine reachable
            # from module-level state, and two resident engines OOM at 7B.
            trainer = _release_training_engine(trainer)
            trainer = self.train_model(
                combined,
                iteration_dir,
                initial_model_path=initialization,
                **train_kwargs,
            )
            stats.optimizer_steps = int(getattr(trainer.state, "global_step", 0))
            stats.retrain_seconds = time.perf_counter() - retrain_start
            # Release the training engine as soon as the checkpoint is saved:
            # leaving it reachable keeps ~55 GB/rank (params + gradients +
            # partitioned optimizer states) resident through the whole next
            # sampling round, and the next retrain then OOMs.
            trainer = _release_training_engine(trainer)
            # Next iteration samples from the model just trained.
            sampling_model_path = iteration_dir

            if monitor_pool:
                row = self._evaluate_monitored(
                    iteration_dir, monitor_pool, tag=f"iter{iteration}"
                )
                row.update(stats.as_dict())
                rows.append(row)

            # The sampling checkpoints are kept on purpose: they are the only
            # durable record of this iteration's collected samples, and a
            # later resume rebuilds the cumulative training set from them.
            # Persist the monitoring rows after every iteration so a crash
            # does not lose the monitoring history either.
            if rank == 0:
                self._write_summary(output_base_dir, experiment_name, rows)

        if rank == 0:
            self._write_summary(output_base_dir, experiment_name, rows)
            wall_seconds = time.perf_counter() - loop_start
            generation_seconds = sum(
                float(row.get("generation_seconds", 0.0)) for row in rows
            )
            verification_seconds = sum(
                float(row.get("verification_seconds", 0.0)) for row in rows
            )
            retrain_seconds = sum(
                float(row.get("retrain_seconds", 0.0)) for row in rows
            )
            _meta.write_metadata(
                output_base_dir,
                f"{experiment_name}_run_metadata.json",
                {
                    "stage": "stage3",
                    "experiment": experiment_name,
                    "started_at": started_at,
                    "seed": self.seed,
                    "base_model": self.base_model_path,
                    "num_iterations": num_iterations,
                    "unlabeled_tasks": len(list(unlabeled_tasks)),
                    "monitoring_tasks": len(monitor_pool),
                    "training_strategy": "restart_from_base" if self.retrain_from_base else "incremental",
                    "rationale_reconstruction": self.reconstruct_rationale,
                    "sampling": {
                        "t_low": self.t_low,
                        "t_high": self.t_high,
                        "k_exploration": self.k_exploration,
                        "t_max_repair": self.t_max_repair,
                        "max_new_tokens": self.max_new_tokens,
                    },
                    "train_kwargs": {
                        key: value
                        for key, value in train_kwargs.items()
                        if isinstance(value, (int, float, str, bool)) or value is None
                    },
                    "totals": {
                        "generation_calls": sum(
                            int(row.get("generation_calls", 0)) for row in rows
                        ),
                        "generation_sequences": sum(
                            int(row.get("generation_sequences", 0)) for row in rows
                        ),
                        "verification_calls": sum(
                            int(row.get("verification_calls", 0)) for row in rows
                        ),
                        "generation_seconds": round(generation_seconds, 3),
                        "verification_seconds": round(verification_seconds, 3),
                        "retrain_seconds": round(retrain_seconds, 3),
                        "wall_seconds": round(wall_seconds, 3),
                        "accounted_worker_seconds": round(
                            generation_seconds + verification_seconds + retrain_seconds, 3
                        ),
                        "verification_worker_share": round(
                            verification_seconds
                            / max(1e-9, generation_seconds + verification_seconds + retrain_seconds),
                            4,
                        ),
                        "engaged_gpus": _meta.engaged_gpus(),
                        "gpu_hours": round(_meta.gpu_hours(wall_seconds), 4),
                    },
                },
            )
        logger.info("Self-training finished; summary written to %s", output_base_dir)
        return rows, list(self.training_data)

    def _write_summary(
        self,
        output_base_dir: str,
        experiment_name: str,
        rows: Sequence[Dict],
    ) -> None:
        """
        Persist the monitoring rows and iteration statistics as JSON.

        Args:
            output_base_dir: Directory for the summary file.
            experiment_name: File name stem.
            rows: Monitoring rows produced by the loop.
        """
        os.makedirs(output_base_dir, exist_ok=True)
        path = os.path.join(output_base_dir, f"{experiment_name}_summary.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "base_model": self.base_model_path,
                    "config": {
                        "t_low": self.t_low,
                        "t_high": self.t_high,
                        "k_exploration": self.k_exploration,
                        "t_max_repair": self.t_max_repair,
                        "max_new_tokens": self.max_new_tokens,
                        "reconstruct_rationale": self.reconstruct_rationale,
                        "retrain_from_base": self.retrain_from_base,
                    },
                    "rows": list(rows),
                    "training_data_size": len(self.training_data),
                },
                handle,
                indent=2,
                ensure_ascii=False,
            )
        logger.info("Wrote summary: %s", path)
