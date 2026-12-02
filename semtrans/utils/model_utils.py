"""
Model/tokenizer loading helpers shared by all stages.

Centralises dtype resolution, pad-token handling, chat-template probing and
optional adapter loading so the three stages behave identically.
"""

from __future__ import annotations

import logging
import os
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logger = logging.getLogger(__name__)

DTYPE_ALIASES = {
    "float32": torch.float32,
    "fp32": torch.float32,
    "float16": torch.float16,
    "fp16": torch.float16,
    "half": torch.float16,
    "bfloat16": torch.bfloat16,
    "bf16": torch.bfloat16,
}


def resolve_dtype(name: Optional[str], device: str = "cuda") -> torch.dtype:
    """
    Resolve a dtype name to a torch dtype, defaulting sensibly per device.

    Args:
        name: One of ``float32``/``float16``/``bfloat16`` (aliases accepted), or
            None to choose automatically.
        device: Target device string.

    Returns:
        The resolved torch dtype.

    Raises:
        ValueError: If ``name`` is not recognised.
    """
    if name is None:
        return torch.bfloat16 if device.startswith("cuda") else torch.float32
    key = str(name).lower()
    if key not in DTYPE_ALIASES:
        raise ValueError(f"unknown dtype {name!r}; expected one of {sorted(DTYPE_ALIASES)}")
    return DTYPE_ALIASES[key]


MODEL_ENV_VARS = (
    "SEMTRANS_BASE_MODEL",
    "SEMTRANS_MODEL_PATH",
)


def _candidate_local_dirs(name: str) -> list:
    """List plausible local directories for a model reference."""
    base = os.path.basename(name.rstrip("/"))
    workspace = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
    return [
        os.path.join(os.getcwd(), name),
        os.path.join(os.getcwd(), "models", base),
        os.path.join(workspace, base),
        os.path.join(workspace, "models", base),
        os.path.expanduser(os.path.join("~", "models", base)),
    ]


def resolve_model_reference(name: str) -> str:
    """
    Resolve a model reference to a locally usable path when possible.

    Resolution order:

    1. ``SEMTRANS_BASE_MODEL`` / ``SEMTRANS_MODEL_PATH`` (explicit override);
    2. the reference itself, when it is an existing path;
    3. a handful of conventional local directories (``./models/<name>`` etc.);
    4. the HuggingFace hub cache, probed with ``local_files_only=True``.

    The unresolved name is returned as a last resort so a networked machine can
    still download it; the resulting error is then the hub's own message.

    Args:
        name: Model id (``Qwen/Qwen2.5-Coder-7B-Instruct``) or filesystem path.

    Returns:
        A path or model id to hand to ``from_pretrained``.
    """
    for variable in MODEL_ENV_VARS:
        candidate = os.environ.get(variable)
        if candidate and os.path.exists(candidate):
            logger.info("Using %s from %s for model %s", variable, candidate, name)
            return candidate

    if os.path.exists(name):
        return name

    for candidate in _candidate_local_dirs(name):
        if os.path.isdir(candidate) and os.path.exists(os.path.join(candidate, "config.json")):
            logger.info("Resolved model %s -> %s", name, candidate)
            return candidate

    try:
        from transformers import AutoConfig

        AutoConfig.from_pretrained(name, local_files_only=True)
        return name
    except Exception:  # not cached (or unreadable): let the caller try the hub
        logger.warning(
            "Model %s is not available locally; from_pretrained may attempt a download",
            name,
        )
        return name


def resolve_device(requested: Optional[str] = None) -> str:
    """
    Choose the torch device to use.

    Under ``torchrun`` (``LOCAL_RANK`` set) a bare ``cuda`` request is pinned to
    the process's own card so DDP ranks do not all pile onto ``cuda:0``.

    Args:
        requested: Explicit device string (``cuda``, ``cuda:1``, ``cpu``) or None.

    Returns:
        ``cuda`` when available and requested (or unspecified), else ``cpu``.
    """
    if requested:
        if requested.startswith("cuda") and not torch.cuda.is_available():
            logger.warning("CUDA requested but unavailable; falling back to CPU")
            return "cpu"
        if requested == "cuda":
            local_rank = os.environ.get("LOCAL_RANK")
            if local_rank is not None:
                return f"cuda:{int(local_rank)}"
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_tokenizer(
    model_path: str,
    padding_side: str = "left",
) -> AutoTokenizer:
    """
    Load a tokenizer with a guaranteed pad token.

    Args:
        model_path: HuggingFace id or local directory.
        padding_side: Padding side; ``left`` is required for batched generation.

    Returns:
        The tokenizer, with ``pad_token`` set when the model lacks one.
    """
    tokenizer = AutoTokenizer.from_pretrained(
        resolve_model_reference(model_path), padding_side=padding_side
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(
    model_path: str,
    device: str = "cuda",
    dtype: Optional[torch.dtype] = None,
    for_training: bool = False,
    gradient_checkpointing: bool = False,
    load_in_4bit: bool = False,
) -> AutoModelForCausalLM:
    """
    Load a causal-LM checkpoint onto a single device.

    Args:
        model_path: HuggingFace id or local directory.
        device: Target device.
        dtype: Torch dtype; defaults to bf16 on CUDA and fp32 on CPU.
        for_training: Whether the model will be trained (enables grad checkpointing
            when requested).
        gradient_checkpointing: Enable activation checkpointing.

    Returns:
        The loaded model on ``device``.
    """
    dtype = dtype or resolve_dtype(None, "cuda" if device == "auto" else device)
    kwargs = {"dtype": dtype}
    if load_in_4bit:
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs["device_map"] = "auto" if device == "auto" else {"": device}
    elif device == "auto":
        kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(
        resolve_model_reference(model_path), **kwargs
    )
    if device != "auto" and not load_in_4bit:
        model.to(device)
    if for_training:
        model.train()
    else:
        model.eval()
    if gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
    return model


def decode_generated_text(tokenizer, sequence) -> str:
    """Decode generated IDs, including DeepSeek-V2's exposed byte-level markers."""
    text = tokenizer.decode(sequence, skip_special_tokens=True)
    model_name = str(getattr(tokenizer, "name_or_path", "")).lower()
    if "deepseek-coder-v2" in model_name:
        text = text.replace("Ċ", "\n").replace("ĉ", "\t").replace("Ġ", " ")
    if "gpt-oss" in model_name and "assistantfinal" in text:
        text = text.rsplit("assistantfinal", 1)[1]
    return text


def model_device(model) -> torch.device:
    """
    Return the device of a model's first parameter.

    Args:
        model: A ``torch.nn.Module``.

    Returns:
        The parameter's device.
    """
    return next(model.parameters()).device


def count_parameters(model) -> int:
    """
    Count trainable parameters.

    Args:
        model: A ``torch.nn.Module``.

    Returns:
        Number of parameters with ``requires_grad=True``.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def has_chat_template(tokenizer) -> bool:
    """
    Report whether a tokenizer defines a chat template.

    Args:
        tokenizer: HuggingFace tokenizer.

    Returns:
        True when a chat template is available.
    """
    return bool(getattr(tokenizer, "chat_template", None))


def resolve_local_path(path: str) -> str:
    """
    Validate that a checkpoint path exists and return it unchanged.

    Args:
        path: Filesystem path or model id.

    Returns:
        The same path.

    Raises:
        FileNotFoundError: If ``path`` looks like a local path but is missing.
    """
    if os.sep in path and not os.path.exists(path):
        raise FileNotFoundError(f"model checkpoint not found: {path}")
    return path
