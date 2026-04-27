"""
OmniSurv Training Module
========================

Training loops, fine-tuning, and optimization utilities.
"""

from omnisurv.training.finetuning import SurvivalFinetuner, train_survival_head
from omnisurv.training.pretraining import EMADistillationTrainer
from omnisurv.training.schedulers import ModalityDropout, get_cosine_schedule

__all__ = [
    "SurvivalFinetuner",
    "train_survival_head",
    "EMADistillationTrainer",
    "ModalityDropout",
    "get_cosine_schedule",
]


def train_foundation_model(config, data_loaders):
    """
    Main training pipeline for OmniSurv.
    
    Runs the full training pipeline:
    1. Phase 1A: EMA Distillation
    2. Phase 1B: Self-supervised pretraining
    3. Phase 1C: Genomic recovery (optional)
    4. Phase 2: Survival fine-tuning
    
    Args:
        config: Configuration dictionary
        data_loaders: Dictionary with train/val/test loaders
    
    Returns:
        Trained model and results
    """
    from omnisurv.training.pipeline import run_full_pipeline
    return run_full_pipeline(config, data_loaders)
