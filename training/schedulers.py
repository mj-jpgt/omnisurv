"""
Training Schedulers
===================

Learning rate schedulers and modality dropout scheduling.
"""

import math
import torch
from typing import Dict, Any, Optional


class ModalityDropout:
    """
    Curriculum-scheduled modality dropout for multimodal training.
    
    Gradually increases dropout rates during training to improve
    robustness to missing modalities.
    
    Args:
        config: Configuration with dropout probabilities
        warmup_epochs: Epochs before full dropout rates
    """
    
    def __init__(
        self,
        config: Dict[str, Any],
        warmup_epochs: int = 5,
    ):
        self.config = config
        self.warmup_epochs = warmup_epochs
        
        # Target dropout rates
        self.p_wsi = config.get("p_drop_wsi", 0.2)
        self.p_clin = config.get("p_drop_clin", 0.1)
        self.p_omics = config.get("p_drop_omics", 0.15)
        self.p_text = config.get("p_drop_text", 0.05)
        
        self.current_epoch = 0
    
    def step(self, epoch: int) -> None:
        """Update current epoch."""
        self.current_epoch = epoch
    
    def get_rates(self) -> Dict[str, float]:
        """
        Get current dropout rates based on curriculum.
        
        Returns:
            Dictionary of dropout rates per modality
        """
        if self.current_epoch >= self.warmup_epochs:
            scale = 1.0
        else:
            scale = self.current_epoch / self.warmup_epochs
        
        return {
            "wsi": self.p_wsi * scale,
            "clinical": self.p_clin * scale,
            "omics": self.p_omics * scale,
            "text": self.p_text * scale,
        }
    
    def should_drop(self, modality: str) -> bool:
        """
        Check if a modality should be dropped.
        
        Args:
            modality: Modality name
        
        Returns:
            True if modality should be dropped
        """
        import random
        rates = self.get_rates()
        p = rates.get(modality, 0.0)
        return random.random() < p


def get_cosine_schedule(
    optimizer: torch.optim.Optimizer,
    num_training_steps: int,
    num_warmup_steps: int = 0,
    min_lr_ratio: float = 0.1,
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Create cosine learning rate schedule with warmup.
    
    Args:
        optimizer: Optimizer
        num_training_steps: Total training steps
        num_warmup_steps: Warmup steps
        min_lr_ratio: Minimum LR as ratio of initial LR
    
    Returns:
        LambdaLR scheduler
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        
        return max(
            min_lr_ratio,
            0.5 * (1.0 + math.cos(math.pi * progress))
        )
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def get_linear_schedule(
    optimizer: torch.optim.Optimizer,
    num_training_steps: int,
    num_warmup_steps: int = 0,
) -> torch.optim.lr_scheduler.LambdaLR:
    """
    Create linear learning rate schedule with warmup.
    
    Args:
        optimizer: Optimizer
        num_training_steps: Total training steps
        num_warmup_steps: Warmup steps
    
    Returns:
        LambdaLR scheduler
    """
    def lr_lambda(current_step: int) -> float:
        if current_step < num_warmup_steps:
            return float(current_step) / float(max(1, num_warmup_steps))
        
        return max(
            0.0,
            float(num_training_steps - current_step) / 
            float(max(1, num_training_steps - num_warmup_steps))
        )
    
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class WarmupScheduler:
    """
    Warmup scheduler that wraps another scheduler.
    
    Args:
        optimizer: Optimizer
        warmup_steps: Number of warmup steps
        base_scheduler: Scheduler to use after warmup
    """
    
    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_steps: int,
        base_scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    ):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.base_scheduler = base_scheduler
        self.current_step = 0
        
        # Store initial LRs
        self.base_lrs = [group["lr"] for group in optimizer.param_groups]
    
    def step(self) -> None:
        """Take a scheduler step."""
        self.current_step += 1
        
        if self.current_step <= self.warmup_steps:
            # Linear warmup
            scale = self.current_step / self.warmup_steps
            for i, group in enumerate(self.optimizer.param_groups):
                group["lr"] = self.base_lrs[i] * scale
        elif self.base_scheduler is not None:
            self.base_scheduler.step()
    
    def get_last_lr(self) -> list:
        """Get current learning rates."""
        return [group["lr"] for group in self.optimizer.param_groups]
