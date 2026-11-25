"""
Reproducibility Utilities.

Ensures deterministic execution across Python standard library, NumPy, and PyTorch.
"""

import os
import random
from typing import Optional
import numpy as np

from src.utils.logger import get_logger

logger = get_logger("SeedManager")


def fix_seed(seed: int = 42) -> int:
    """
    Sets random seeds across random, numpy, os, and torch (if installed)
    to enforce experiment reproducibility.

    Args:
        seed: The integer random seed to set.

    Returns:
        The seed integer that was set.
    """
    # Python built-in random
    random.seed(seed)

    # Operating system hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)

    # NumPy random seed
    np.random.seed(seed)

    # PyTorch seeds (if torch is installed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        logger.debug(f"PyTorch seed fixed to: {seed}")
    except ImportError:
        pass

    logger.info(f"Deterministic seed globally set to: {seed}")
    return seed


def get_seed_generator(seed: int = 42) -> np.random.Generator:
    """
    Returns a NumPy random Generator initialized with the specified seed.
    Recommended over legacy np.random for stateful reproducibility.
    """
    return np.random.default_rng(seed)
