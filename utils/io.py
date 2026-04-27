"""
I/O Utilities
=============

Functions for saving and loading checkpoints and results.
"""

import json
import torch
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime


def save_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    epoch: int = 0,
    config: Optional[Dict[str, Any]] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> None:
    """
    Save a training checkpoint.
    
    Args:
        path: Path to save checkpoint
        model: Model to save
        optimizer: Optional optimizer state
        scheduler: Optional scheduler state
        epoch: Current epoch
        config: Configuration dictionary
        extra: Additional data to save
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "timestamp": datetime.now().isoformat(),
    }
    
    if optimizer is not None:
        checkpoint["optimizer_state_dict"] = optimizer.state_dict()
    
    if scheduler is not None:
        checkpoint["scheduler_state_dict"] = scheduler.state_dict()
    
    if config is not None:
        checkpoint["config"] = config
    
    if extra is not None:
        checkpoint.update(extra)
    
    torch.save(checkpoint, path)
    print(f"Saved checkpoint to {path}")


def load_checkpoint(
    path: str,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[Any] = None,
    device: str = "cpu",
    strict: bool = True,
) -> Dict[str, Any]:
    """
    Load a training checkpoint.
    
    Args:
        path: Path to checkpoint
        model: Model to load weights into
        optimizer: Optional optimizer to load state into
        scheduler: Optional scheduler to load state into
        device: Device to load to
        strict: Whether to strictly enforce state dict matching
    
    Returns:
        Dictionary with checkpoint metadata
    """
    checkpoint = torch.load(path, map_location=device)
    
    model.load_state_dict(checkpoint["model_state_dict"], strict=strict)
    
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    
    print(f"Loaded checkpoint from {path} (epoch {checkpoint.get('epoch', 'N/A')})")
    
    return {
        "epoch": checkpoint.get("epoch", 0),
        "config": checkpoint.get("config"),
        "timestamp": checkpoint.get("timestamp"),
    }


def save_results(
    results: Dict[str, Any],
    path: str,
    indent: int = 2,
) -> None:
    """
    Save results dictionary to JSON.
    
    Args:
        results: Results dictionary
        path: Path to save JSON
        indent: JSON indentation level
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    
    def default_serializer(obj):
        if isinstance(obj, (torch.Tensor,)):
            return obj.tolist()
        if hasattr(obj, "__dict__"):
            return str(obj)
        return str(obj)
    
    with open(path, "w") as f:
        json.dump(results, f, indent=indent, default=default_serializer)
    
    print(f"Saved results to {path}")


def load_results(path: str) -> Dict[str, Any]:
    """
    Load results dictionary from JSON.
    
    Args:
        path: Path to JSON file
    
    Returns:
        Results dictionary
    """
    with open(path, "r") as f:
        return json.load(f)


def get_run_dir(base_dir: str = "training_runs", prefix: str = "") -> Path:
    """
    Create a timestamped run directory.
    
    Args:
        base_dir: Base directory for runs
        prefix: Optional prefix for run name
    
    Returns:
        Path to new run directory
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = f"{prefix}_{timestamp}" if prefix else timestamp
    run_dir = Path(base_dir) / name
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
