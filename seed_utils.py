"""
Centralized random seed management for reproducibility.

Use set_seed(seed_value) at the start of any script to ensure all randomness
is controlled across Python, NumPy, PyTorch (CPU and CUDA).
"""

import random
import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Set random seed for all libraries to ensure reproducibility.

    Args:
        seed: Seed value (default: 42)

    Usage:
        from seed_utils import set_seed
        set_seed(42)
    """
    # Python random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch CPU
    torch.manual_seed(seed)

    # PyTorch CUDA (all GPUs if available)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Additional determinism flags (can slow down training slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    print(f"Random seed set to {seed}")
