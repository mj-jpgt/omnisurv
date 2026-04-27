"""
Survival Fine-tuning
====================

Fine-tuning strategies for survival prediction including LP-FT.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast, GradScaler
import numpy as np
from typing import Dict, Optional, Any, Tuple
from tqdm import tqdm

from omnisurv.models.heads import CoxLoss, StratifiedCoxLoss


class SurvivalFinetuner:
    """
    Fine-tuner for survival prediction using LP-FT strategy.
    
    LP-FT (Linear Probing then Fine-Tuning):
    1. First freeze backbone and train only the survival head
    2. Then unfreeze backbone with lower learning rate
    
    Args:
        model: Foundation model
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
        
        # Loss function
        if config.get("stratified_cox", True):
            self.criterion = StratifiedCoxLoss(
                min_group_size=config.get("strat_min_group", 5),
                pan_weight=config.get("strat_pan_weight", 0.3),
            )
        else:
            self.criterion = CoxLoss()
        
        # AMP scaler
        self.scaler = GradScaler() if config.get("use_amp", True) else None
        
    def train(
        self,
        train_loader: torch.utils.data.DataLoader,
        val_loader: torch.utils.data.DataLoader,
        n_epochs: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Run LP-FT training.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            n_epochs: Total epochs (default from config)
        
        Returns:
            Training history dictionary
        """
        n_epochs = n_epochs or self.config.get("surv_epochs", 50)
        lp_epochs = self.config.get("lp_epochs", 5)
        patience = self.config.get("patience", 10)
        
        history = {"train_loss": [], "val_loss": [], "val_c_index": []}
        best_val_c = 0.5
        patience_counter = 0
        best_state = None
        
        # Phase 1: Linear Probing (freeze backbone)
        print(f"\n Phase 1: Linear Probing ({lp_epochs} epochs)")
        self._freeze_backbone()
        
        optimizer = torch.optim.AdamW(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=self.config.get("surv_lr", 5e-5),
            weight_decay=self.config.get("surv_weight_decay", 1e-3),
        )
        
        for epoch in range(lp_epochs):
            train_loss = self._train_epoch(train_loader, optimizer)
            val_loss, val_c = self._validate(val_loader)
            
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_c_index"].append(val_c)
            
            print(f"  LP Epoch {epoch+1}/{lp_epochs}: "
                  f"train_loss={train_loss:.4f}, val_c={val_c:.4f}")
            
            if val_c > best_val_c:
                best_val_c = val_c
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
        
        # Phase 2: Fine-tuning (unfreeze backbone with lower LR)
        print(f"\n Phase 2: Fine-tuning ({n_epochs - lp_epochs} epochs)")
        self._unfreeze_backbone()
        
        # Differential learning rates
        backbone_lr = self.config.get("surv_lr", 5e-5) * self.config.get("ft_backbone_lr_mult", 0.1)
        head_lr = self.config.get("surv_lr", 5e-5)
        
        param_groups = [
            {"params": self._get_backbone_params(), "lr": backbone_lr},
            {"params": self._get_head_params(), "lr": head_lr},
        ]
        
        optimizer = torch.optim.AdamW(
            param_groups,
            weight_decay=self.config.get("surv_weight_decay", 1e-3),
        )
        
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=n_epochs - lp_epochs
        )
        
        for epoch in range(lp_epochs, n_epochs):
            train_loss = self._train_epoch(train_loader, optimizer)
            val_loss, val_c = self._validate(val_loader)
            scheduler.step()
            
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["val_c_index"].append(val_c)
            
            print(f"  FT Epoch {epoch+1}/{n_epochs}: "
                  f"train_loss={train_loss:.4f}, val_c={val_c:.4f}")
            
            if val_c > best_val_c:
                best_val_c = val_c
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break
        
        # Restore best model
        if best_state is not None:
            self.model.load_state_dict(best_state)
        
        history["best_val_c"] = best_val_c
        return history
    
    def _train_epoch(
        self,
        loader: torch.utils.data.DataLoader,
        optimizer: torch.optim.Optimizer,
    ) -> float:
        """Train for one epoch."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0
        
        for batch in loader:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            
            optimizer.zero_grad()
            
            if self.scaler is not None:
                with autocast():
                    risk = self.model(batch, self.device, mode="survival")
                    if isinstance(self.criterion, StratifiedCoxLoss):
                        loss = self.criterion(
                            risk, batch["times"], batch["events"], batch["cancer_type_id"]
                        )
                    else:
                        loss = self.criterion(risk, batch["times"], batch["events"])
                
                self.scaler.scale(loss).backward()
                
                if self.config.get("grad_clip", 1.0) > 0:
                    self.scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config["grad_clip"]
                    )
                
                self.scaler.step(optimizer)
                self.scaler.update()
            else:
                risk = self.model(batch, self.device, mode="survival")
                if isinstance(self.criterion, StratifiedCoxLoss):
                    loss = self.criterion(
                        risk, batch["times"], batch["events"], batch["cancer_type_id"]
                    )
                else:
                    loss = self.criterion(risk, batch["times"], batch["events"])
                
                loss.backward()
                
                if self.config.get("grad_clip", 1.0) > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.config["grad_clip"]
                    )
                
                optimizer.step()
            
            total_loss += loss.item()
            n_batches += 1
        
        return total_loss / max(n_batches, 1)
    
    @torch.no_grad()
    def _validate(
        self,
        loader: torch.utils.data.DataLoader,
    ) -> Tuple[float, float]:
        """Validate and compute C-index."""
        from lifelines.utils import concordance_index
        
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        
        all_risks = []
        all_times = []
        all_events = []
        
        for batch in loader:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            
            risk = self.model(batch, self.device, mode="survival")
            
            if isinstance(self.criterion, StratifiedCoxLoss):
                loss = self.criterion(
                    risk, batch["times"], batch["events"], batch["cancer_type_id"]
                )
            else:
                loss = self.criterion(risk, batch["times"], batch["events"])
            
            total_loss += loss.item()
            n_batches += 1
            
            all_risks.extend(risk.cpu().numpy().tolist())
            all_times.extend(batch["times"].cpu().numpy().tolist())
            all_events.extend(batch["events"].cpu().numpy().tolist())
        
        avg_loss = total_loss / max(n_batches, 1)
        
        try:
            c_index = concordance_index(all_times, -np.array(all_risks), all_events)
        except Exception:
            c_index = 0.5
        
        return avg_loss, c_index
    
    def _freeze_backbone(self) -> None:
        """Freeze backbone parameters."""
        for name, param in self.model.named_parameters():
            if "survival_head" not in name and "baseline_hazard" not in name:
                param.requires_grad = False
    
    def _unfreeze_backbone(self) -> None:
        """Unfreeze all parameters."""
        for param in self.model.parameters():
            param.requires_grad = True
    
    def _get_backbone_params(self):
        """Get backbone parameters."""
        return [p for n, p in self.model.named_parameters() 
                if "survival_head" not in n and "baseline_hazard" not in n and p.requires_grad]
    
    def _get_head_params(self):
        """Get head parameters."""
        return [p for n, p in self.model.named_parameters() 
                if ("survival_head" in n or "baseline_hazard" in n) and p.requires_grad]


def train_survival_head(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    val_loader: torch.utils.data.DataLoader,
    config: Dict[str, Any],
    device: str = "cuda",
) -> Dict[str, Any]:
    """
    Convenience function for survival fine-tuning.
    
    Args:
        model: Foundation model
        train_loader: Training data
        val_loader: Validation data
        config: Configuration
        device: Device
    
    Returns:
        Training history
    """
    finetuner = SurvivalFinetuner(model, config, device)
    return finetuner.train(train_loader, val_loader)
