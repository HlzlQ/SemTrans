"""
Global seed control for reproducible runs.

Reviewer-visible variance experiments (multiple seeds, mean +/- std) require
that *every* source of randomness is driven by the configured seed: data
sampling/shuffling, model initialisation, dropout, and -- critically -- the
high-temperature sampling in Stage III, which otherwise depends on the global
torch RNG state left over by whatever ran before it.
"""

from __future__ import annotations

import logging
import os
import random

logger = logging.getLogger(__name__)


def set_global_seed(seed: int) -> int:
    """
    Seed ``random``, ``numpy`` (when installed) and ``torch`` (CPU + CUDA).

    Args:
        seed: The seed value.

    Returns:
        The seed that was applied.
    """
    seed = int(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed % (2**32))
    except ImportError:  # pragma: no cover - numpy is a transitive dependency
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover - torch is always available here
        pass
    logger.debug("Global seed set to %d", seed)
    return seed
