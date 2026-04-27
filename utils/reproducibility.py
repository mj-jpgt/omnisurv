"""
Reproducibility Utilities
=========================

Functions for ensuring reproducible experiments.
"""

import os
import sys
import random
import numpy as np
import torch
from typing import Dict, Any


def set_seed(seed: int = 42) -> None:
    """
    Set random seeds for reproducibility across all libraries.
    
    Args:
        seed: Random seed value (default: 42)
    
    Note:
        This sets seeds for:
        - Python's random module
        - NumPy
        - PyTorch (CPU and CUDA)
        - PYTHONHASHSEED environment variable
        - cuDNN deterministic mode
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def log_environment() -> Dict[str, Any]:
    """
    Log the current environment for reproducibility tracking.
    
    Returns:
        Dictionary containing environment information including:
        - Python version
        - PyTorch version
        - CUDA version
        - GPU information
        - NumPy version
    """
    env_info = {
        "python": sys.version,
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda if torch.cuda.is_available() else "N/A",
        "cudnn": torch.backends.cudnn.version() if torch.cuda.is_available() else "N/A",
        "numpy": np.__version__,
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
    }
    
    if torch.cuda.is_available():
        env_info["gpu_names"] = [
            torch.cuda.get_device_name(i) 
            for i in range(torch.cuda.device_count())
        ]
        env_info["gpu_memory"] = [
            f"{torch.cuda.get_device_properties(i).total_memory / 1e9:.1f}GB"
            for i in range(torch.cuda.device_count())
        ]
    
    return env_info


def get_deterministic_dataloader_kwargs() -> Dict[str, Any]:
    """
    Get DataLoader kwargs for deterministic behavior.
    
    Returns:
        Dictionary of kwargs to pass to DataLoader for reproducibility.
    """
    def seed_worker(worker_id):
        worker_seed = torch.initial_seed() % 2**32
        np.random.seed(worker_seed)
        random.seed(worker_seed)
    
    g = torch.Generator()
    g.manual_seed(0)
    
    return {
        "worker_init_fn": seed_worker,
        "generator": g,
    }
