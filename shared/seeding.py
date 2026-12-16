"""Global deterministic seeding utility for Datavidia Arkavidia 11.0."""

import os
import random
from typing import Optional

import numpy as np

DEFAULT_SEED: int = 42


def seed_everything(seed: int = DEFAULT_SEED, deterministic_torch: bool = True) -> int:
    """Set global deterministic seed across Python, NumPy, PyTorch, and env vars.

    Args:
        seed: Integer random seed (default: 42).
        deterministic_torch: Whether to enforce deterministic cuDNN/CUDA algorithms.

    Returns:
        The seed value that was configured.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "12")

    random.seed(seed)
    np.random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic_torch:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

    return seed
