"""
Run-metadata helpers for the reproducibility appendix (reviewer concern #6).

Every training/evaluation entry point records a small JSON next to its outputs
with the information the reproducibility checklist asks for: seeds, sample and
generation counts, token/sequence-length statistics, wall-clock and GPU-hours,
verification cost share, and tool versions.  GPU-hours are wall-clock seconds
multiplied by the number of engaged ranks (``WORLD_SIZE`` under ``torchrun``,
else one GPU when CUDA is available).
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import Dict, Optional

logger = logging.getLogger(__name__)


def utc_now() -> str:
    """Current UTC timestamp in ISO-8601."""
    return datetime.now(timezone.utc).isoformat()


def engaged_gpus() -> int:
    """
    Number of GPUs this run engages (for GPU-hour accounting).

    Under ``torchrun`` this is ``WORLD_SIZE``; otherwise it is 1 on a CUDA
    machine and 0 on CPU-only runs.
    """
    world = int(os.environ.get("WORLD_SIZE", "1") or "1")
    if world > 1:
        return world
    try:
        import torch

        return 1 if torch.cuda.is_available() else 0
    except ImportError:  # pragma: no cover
        return 0


def gpu_hours(wall_seconds: float, gpus: Optional[int] = None) -> float:
    """GPU-hours for ``wall_seconds`` on ``gpus`` engaged GPUs."""
    gpus = engaged_gpus() if gpus is None else gpus
    return wall_seconds * gpus / 3600.0


def write_metadata(output_dir: str, name: str, payload: Dict) -> str:
    """
    Write ``payload`` as ``<output_dir>/<name>`` (JSON) and return the path.

    Args:
        output_dir: Destination directory (created if needed).
        name: File name, e.g. ``stage1_run_metadata.json``.
        payload: JSON-serialisable metadata.
    """
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, name)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    logger.info("Run metadata written to %s", path)
    return path
