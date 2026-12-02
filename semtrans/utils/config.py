"""
Configuration loading and path resolution.

Config files use paths relative to the repository root. Datasets are bundled
under ``data/`` and ``evaluation_dataset/``; :func:`resolve_data_path` applies
a deterministic fallback chain so a missing file produces a clear error instead
of a silent zero-sample run.
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, Mapping, Optional

import yaml

logger = logging.getLogger(__name__)

#: Root of the SemTrans repository (the directory containing ``semtrans/``).
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

DATA_ENV_VARS = {
    "pyx": ("SEMTRANS_PYX_PATH",),
    "d2": ("SEMTRANS_D2_PATH",),
    "humaneval_x": ("SEMTRANS_HUMANEVAL_X_PATH",),
    "humaneval_x_cpp": ("SEMTRANS_HUMANEVAL_X_CPP_PATH",),
    "humaneval_x_python": ("SEMTRANS_HUMANEVAL_X_PYTHON_PATH",),
    "codebert": ("SEMTRANS_CODEBERT_PATH",),
    "transcoder": ("SEMTRANS_TRANSCODER_PATH",),
    "codenet": ("SEMTRANS_CODENET_PATH",),
}


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load a YAML configuration file.

    Args:
        config_path: Path to the YAML file.

    Returns:
        Parsed configuration.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file is empty or not a mapping.
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"config not found: {config_path}")
    with open(config_path, "r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"config {config_path} did not parse to a mapping")
    return config


def get(config: Mapping[str, Any], dotted_key: str, default: Any = None) -> Any:
    """
    Read a nested configuration value with a dotted key.

    Args:
        config: Configuration mapping.
        dotted_key: Key path such as ``stage1.num_epochs``.
        default: Value returned when the path is absent.

    Returns:
        The resolved value or ``default``.
    """
    node: Any = config
    for part in dotted_key.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return default
        node = node[part]
    return node


def merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge ``override`` into ``base``.

    Args:
        base: Base mapping (not modified).
        override: Values that take precedence.

    Returns:
        A new merged dictionary.
    """
    result: Dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = merge(result[key], value)
        else:
            result[key] = value
    return result


CANDIDATE_ROOTS = (os.getcwd(), REPO_ROOT)


def resolve_data_path(path: Optional[str], kind: Optional[str] = None) -> Optional[str]:
    """
    Resolve a data path, trying several roots and environment overrides.

    Args:
        path: Path as written in the config (may be relative or absolute).
        kind: Optional dataset kind (``pyx``, ``d2``, ``humaneval_x``) used to
            consult ``SEMTRANS_*_PATH`` environment variables first.

    Returns:
        An existing absolute path, or ``None`` when nothing matched.
    """
    if kind and kind in DATA_ENV_VARS:
        for variable in DATA_ENV_VARS[kind]:
            candidate = os.environ.get(variable)
            if candidate and os.path.exists(candidate):
                return os.path.abspath(candidate)

    if not path:
        return None
    if os.path.isabs(path):
        return path if os.path.exists(path) else None

    for root in CANDIDATE_ROOTS:
        candidate = os.path.abspath(os.path.join(root, path))
        if os.path.exists(candidate):
            return candidate
    return None


def require_data_path(path: Optional[str], kind: str) -> str:
    """
    Resolve a data path or raise a descriptive error.

    Args:
        path: Configured path.
        kind: Dataset kind used in the error message and env-var lookup.

    Returns:
        The resolved absolute path.

    Raises:
        FileNotFoundError: If the dataset cannot be located.
    """
    resolved = resolve_data_path(path, kind=kind)
    if resolved is None:
        env_hint = ", ".join(DATA_ENV_VARS.get(kind, ()))
        raise FileNotFoundError(
            f"could not locate the {kind} dataset (configured path: {path!r}). "
            f"Set it in the config or via {env_hint or 'the environment'}."
        )
    logger.info("Resolved %s dataset: %s", kind, resolved)
    return resolved


def training_section(config: Mapping[str, Any]) -> Dict[str, Any]:
    """
    Extract the shared ``training`` section with sane defaults.

    Args:
        config: Full configuration.

    Returns:
        Dictionary of training keyword arguments.
    """
    section = dict(config.get("training") or {})
    defaults = {
        "learning_rate": 1e-5,
        "weight_decay": 0.01,
        "per_device_batch_size": 2,
        "gradient_accumulation_steps": 32,
        "warmup_ratio": 0.03,
        "bf16": True,
        "max_grad_norm": 1.0,
        "save_steps": 1000,
        "logging_steps": 20,
    }
    for key, value in defaults.items():
        section.setdefault(key, value)
    return section
