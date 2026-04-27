"""
Self-Supervised Pretraining
===========================

EMA distillation and self-supervised pretraining for representation learning.
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, Optional
from tqdm import tqdm

from omnisurv.models.losses import VICRegLoss, InfoNCELoss, ConsistencyLoss


class EMADistillationTrainer:
    """
    EMA distillation trainer for self-supervised pretraining.
    
    Uses an exponential moving average teacher to provide stable targets
    for the student model, similar to BYOL/EMA-based methods.
    
    Args:
        model: Student model
        device: Target device
        lr: Learning rate
        ema_decay: EMA decay rate
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = "cuda",
        lr: float = 1e-3,
        ema_decay: float = 0.996,
    ):
        self.model = model
        self.device = device
        self.lr = lr
        self.ema_decay = ema_decay
        
        # Create EMA teacher
        self.teacher = copy.deepcopy(model)
        for param in self.teacher.parameters():
            param.requires_grad = False
        
        self.model.to(device)
        self.teacher.to(device)
        
        # Losses
        self.vicreg = VICRegLoss()
        self.consistency = ConsistencyLoss()
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=lr,
            weight_decay=1e-4,
        )
    
    @torch.no_grad()
    def _update_teacher(self) -> None:
        """Update teacher with EMA of student weights."""
        for t_param, s_param in zip(self.teacher.parameters(), self.model.parameters()):
            t_param.data = self.ema_decay * t_param.data + (1 - self.ema_decay) * s_param.data
    
    def train_epoch(
        self,
        loader: torch.utils.data.DataLoader,
        epoch: int = 0,
    ) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Args:
            loader: Training data loader
            epoch: Current epoch number
        
        Returns:
            Dictionary of loss values
        """
        self.model.train()
        self.teacher.eval()
        
        total_loss = 0.0
        total_vicreg = 0.0
        total_consist = 0.0
        n_batches = 0
        
        for batch in tqdm(loader, desc=f"EMA Epoch {epoch+1}"):
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            
            self.optimizer.zero_grad()
            
            # Student forward
            student_emb = self.model(batch, self.device, mode="embed")
            
            # Teacher forward (no grad)
            with torch.no_grad():
                teacher_emb = self.teacher(batch, self.device, mode="embed")
            
            # VICReg loss on student
            vicreg_out = self.vicreg(student_emb, student_emb)
            vicreg_loss = vicreg_out["loss"]
            
            # Consistency with teacher
            consist_loss = self.consistency(student_emb, teacher_emb)
            
            # Total loss
            loss = vicreg_loss + 0.5 * consist_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            # Update teacher
            self._update_teacher()
            
            total_loss += loss.item()
            total_vicreg += vicreg_loss.item()
            total_consist += consist_loss.item()
            n_batches += 1
        
        return {
            "loss": total_loss / max(n_batches, 1),
            "vicreg": total_vicreg / max(n_batches, 1),
            "consistency": total_consist / max(n_batches, 1),
        }
    
    def train(
        self,
        loader: torch.utils.data.DataLoader,
        n_epochs: int = 10,
    ) -> Dict[str, list]:
        """
        Run full EMA distillation training.
        
        Args:
            loader: Training data loader
            n_epochs: Number of epochs
        
        Returns:
            Training history
        """
        history = {"loss": [], "vicreg": [], "consistency": []}
        
        for epoch in range(n_epochs):
            metrics = self.train_epoch(loader, epoch)
            
            for key in history:
                history[key].append(metrics[key])
            
            print(f"  Epoch {epoch+1}/{n_epochs}: "
                  f"loss={metrics['loss']:.4f}, vicreg={metrics['vicreg']:.4f}")
        
        return history


class SelfSupervisedPretrainer:
    """
    Self-supervised pretrainer with multiple objectives.
    
    Combines VICReg, InfoNCE, and masked prediction losses
    for robust representation learning.
    
    Args:
        model: Model to pretrain
        config: Configuration dictionary
        device: Target device
    """
    
    def __init__(
        self,
        model: nn.Module,
        config: Dict[str, Any],
        device: str = "cuda",
    ):
        self.model = model
        self.config = config
        self.device = device
        
        # Losses
        self.vicreg = VICRegLoss(
            sim_weight=config.get("vicreg_sim_weight", 25.0),
            var_weight=config.get("vicreg_var_weight", 25.0),
            cov_weight=config.get("vicreg_cov_weight", 1.0),
        )
        self.infonce = InfoNCELoss(init_temp=0.07)
        
        # Optimizer
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.get("pretrain_lr", 5e-4),
            weight_decay=1e-4,
        )
        
        self.model.to(device)
    
    def train_epoch(
        self,
        loader: torch.utils.data.DataLoader,
        epoch: int = 0,
    ) -> Dict[str, float]:
        """Train for one epoch."""
        self.model.train()
        
        total_loss = 0.0
        n_batches = 0
        
        for batch in tqdm(loader, desc=f"Pretrain Epoch {epoch+1}"):
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            
            self.optimizer.zero_grad()
            
            # Get embeddings
            emb = self.model(batch, self.device, mode="embed")
            
            # VICReg
            vicreg_out = self.vicreg(emb, emb)
            loss = vicreg_out["loss"]
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        return {"loss": total_loss / max(n_batches, 1)}
    
    def train(
        self,
        loader: torch.utils.data.DataLoader,
        n_epochs: int = 15,
    ) -> Dict[str, list]:
        """Run pretraining."""
        history = {"loss": []}
        
        for epoch in range(n_epochs):
            metrics = self.train_epoch(loader, epoch)
            history["loss"].append(metrics["loss"])
            print(f"  Epoch {epoch+1}/{n_epochs}: loss={metrics['loss']:.4f}")
        
        return history
