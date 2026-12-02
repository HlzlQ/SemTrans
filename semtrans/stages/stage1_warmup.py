"""
Stage I: Execution Semantics Warm-up.

Multi-task full-parameter fine-tuning on the PyX corpus.  The joint objective is

    L_I(theta) = L_intent + lambda * (L_fwd + L_bwd)

with three task-specific prompts (see :mod:`semtrans.prompts`):

1. **Intent alignment** -- ``nl`` -> Python implementation.
2. **Forward execution simulation** -- code + concrete input -> execution
   monologue + the resulting output.
3. **Backward abstraction reasoning** -- code + expected output -> reasoning
   monologue + one input that produces that output.

PyX stores exactly one of ``nl`` / ``fwd_mnl`` / ``bwd_mnl`` per record, so each
record yields exactly one sample; the conversion lives in
:func:`semtrans.utils.data_utils.build_stage1_samples`.  The output of this stage
is the base model M0 used by Stages II and III.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence

import torch
from transformers import Trainer, TrainingArguments

from semtrans.utils.data_utils import (
    DataCollatorForCausalLM,
    build_stage1_samples,
    make_lm_dataset,
    summarize_samples,
)
from semtrans.utils.model_utils import (
    has_chat_template,
    load_model,
    load_tokenizer,
    resolve_device,
    resolve_dtype,
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ExecutionSemanticsWarmup:
    """
    Stage I: execution-semantics warm-up over the PyX corpus.

    Example:
        >>> warmup = ExecutionSemanticsWarmup(model_name="Qwen/Qwen2.5-Coder-7B-Instruct")
        >>> samples = warmup.prepare_pyx_data(pyx_records)
        >>> warmup.train(samples, output_dir="models/stage1")   # doctest: +SKIP
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-Coder-7B-Instruct",
        lambda_weight: float = 1.0,
        device: Optional[str] = None,
        dtype: Optional[str] = None,
        load_model_now: bool = True,
        gradient_checkpointing: bool = False,
    ):
        """
        Args:
            model_name: Base checkpoint (HuggingFace id or local path).
            lambda_weight: Weight ``lambda`` of the forward/backward losses.
            device: Torch device; defaults to CUDA when available.
            dtype: One of ``float32``/``float16``/``bfloat16``; defaults to bf16
                on CUDA and fp32 on CPU.
            load_model_now: Load model weights immediately.  Set to False to only
                prepare data (useful for cheap schema checks).
            gradient_checkpointing: Enable activation checkpointing for training.
        """
        self.model_name = model_name
        self.lambda_weight = lambda_weight
        self.device = resolve_device(device)
        self.dtype = resolve_dtype(dtype, self.device)
        self.gradient_checkpointing = gradient_checkpointing

        logger.info("Loading tokenizer: %s", model_name)
        self.tokenizer = load_tokenizer(model_name, padding_side="right")
        self.model = None
        if load_model_now:
            logger.info("Loading model %s on %s (%s)", model_name, self.device, self.dtype)
            self.model = load_model(
                model_name,
                device=self.device,
                dtype=self.dtype,
                for_training=True,
                gradient_checkpointing=gradient_checkpointing,
            )

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------
    def prepare_pyx_data(
        self,
        pyx_samples: Sequence[Dict],
        task_types: Optional[Sequence[str]] = None,
    ) -> List[Dict]:
        """
        Convert PyX records into the three Stage I task formats.

        Args:
            pyx_samples: PyX records with ``id``/``nl``/``fwd_mnl``/``bwd_mnl``/
                ``response``.
            task_types: Optional subset of ``intent``/``forward``/``backward``.

        Returns:
            Samples with ``id``, ``task_type``, ``prompt``, ``completion`` and
            ``weight``.
        """
        samples = build_stage1_samples(
            pyx_samples,
            lambda_weight=self.lambda_weight,
            task_types=task_types,
        )
        counts = summarize_samples(samples)
        logger.info(
            "Prepared Stage I samples: intent=%d forward=%d backward=%d (total=%d)",
            counts["intent"],
            counts["forward"],
            counts["backward"],
            counts["total"],
        )
        for task_type in ("intent", "forward", "backward"):
            if counts[task_type] == 0:
                logger.warning("No samples for task type %r", task_type)
        return samples

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    def train(
        self,
        pyx_data: Optional[Sequence[Dict]] = None,
        output_dir: str = "./models/stage1_warmup",
        num_epochs: int = 2,
        batch_size: int = 2,
        gradient_accumulation_steps: int = 32,
        learning_rate: float = 1e-5,
        save_steps: int = 500,
        max_length: int = 4096,
        warmup_ratio: float = 0.03,
        weight_decay: float = 0.01,
        logging_steps: int = 10,
        max_steps: int = -1,
        samples: Optional[Sequence[Dict]] = None,
        use_chat_template: Optional[bool] = None,
        seed: int = 42,
        deepspeed: Optional[str] = None,
    ) -> Trainer:
        """
        Fine-tune the model on the three PyX tasks.

        Args:
            pyx_data: Raw PyX records; converted on the fly.
            output_dir: Directory for the checkpoint and logs.
            num_epochs: Number of training epochs.
            batch_size: Per-device micro batch size.
            gradient_accumulation_steps: Accumulation steps (per-device batch x
                accumulation is the effective batch size).
            learning_rate: Peak learning rate.
            save_steps: Checkpoint interval.
            max_length: Maximum sequence length.
            warmup_ratio: Fraction of steps used for linear warm-up.
            weight_decay: AdamW weight decay.
            logging_steps: Logging interval.
            max_steps: Cap on optimizer steps (``-1`` = derive from epochs).
            samples: Pre-formatted samples from :meth:`prepare_pyx_data`; when
                given, ``pyx_data`` may be omitted.
            use_chat_template: Override chat-template detection.
            seed: Training seed.

        Returns:
            The fitted ``Trainer``.

        Raises:
            ValueError: If neither ``samples`` nor ``pyx_data`` is provided, or if
                no samples could be constructed.
        """
        if self.model is None:
            logger.info("Model not loaded yet; loading %s", self.model_name)
            self.model = load_model(
                self.model_name,
                device=self.device,
                dtype=self.dtype,
                for_training=True,
                gradient_checkpointing=self.gradient_checkpointing,
            )

        if samples is None:
            if pyx_data is None:
                raise ValueError("provide either `samples` or `pyx_data`")
            samples = self.prepare_pyx_data(pyx_data)
        if not samples:
            raise ValueError(
                "no Stage I training samples were produced; check the PyX schema"
            )

        if use_chat_template is None:
            use_chat_template = has_chat_template(self.tokenizer)

        dataset = make_lm_dataset(
            samples,
            self.tokenizer,
            max_length=max_length,
            use_chat_template=use_chat_template,
            weight_key="weight",
        )
        collator = DataCollatorForCausalLM(self.tokenizer)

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
            bf16=self.dtype == torch.bfloat16,
            fp16=self.dtype == torch.float16,
            logging_steps=logging_steps,
            save_steps=save_steps,
            save_total_limit=2,
            save_strategy="steps",
            eval_strategy="no",
            report_to="none",
            seed=seed,
            data_seed=seed,
            remove_unused_columns=False,
            gradient_checkpointing=self.gradient_checkpointing,
            deepspeed=deepspeed,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=dataset,
            data_collator=collator,
            processing_class=self.tokenizer,
        )

        logger.info(
            "Stage I training: %d samples, %d epochs, lr=%g, batch=%dx%d, max_len=%d, lambda=%g",
            len(samples),
            num_epochs,
            learning_rate,
            batch_size,
            gradient_accumulation_steps,
            max_length,
            self.lambda_weight,
        )
        trainer.train()
        if trainer.is_world_process_zero():
            trainer.save_model(output_dir)
            self.tokenizer.save_pretrained(output_dir)
        logger.info("Stage I checkpoint saved to %s", output_dir)
        return trainer

    def save_model(self, output_dir: str) -> None:
        """
        Save the current model and tokenizer.

        Args:
            output_dir: Destination directory.
        """
        if self.model is None:
            raise RuntimeError("no model to save")
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        logger.info("Model saved to %s", output_dir)
