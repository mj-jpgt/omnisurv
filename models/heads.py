"""
Prediction Heads
================

Output heads for survival prediction and auxiliary tasks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import numpy as np


class SurvivalHead(nn.Module):
    """
    Simple MLP head for continuous risk prediction.
    
    Args:
        d_in: Input dimension
        hidden_dim: Hidden layer dimension
        dropout: Dropout rate
    """
    
    def __init__(
        self, 
        d_in: int = 128, 
        hidden_dim: int = 64,
        dropout: float = 0.1
    ):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict risk score.
        
        Args:
            x: Patient embedding of shape (B, d_in)
        
        Returns:
            Risk scores of shape (B,)
        """
        return self.head(x).squeeze(-1)


class DiscreteTimeHead(nn.Module):
    """
    Discrete-time survival head (Nnet-survival / Logistic-Hazard).
    
    Predicts hazard probability for each time bin, enabling:
    - Survival curve estimation
    - Time-dependent predictions
    - Better calibration
    
    Args:
        d_in: Input dimension
        n_bins: Number of time bins
        hidden_dim: Hidden layer dimension
        dropout: Dropout rate
    
    Reference:
        Kvamme et al. "Continuous and Discrete-Time Survival Prediction" (2019)
    """
    
    def __init__(
        self, 
        d_in: int = 128, 
        n_bins: int = 10,
        hidden_dim: int = 64,
        dropout: float = 0.1
    ):
        super().__init__()
        self.n_bins = n_bins
        
        self.head = nn.Sequential(
            nn.Linear(d_in, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_bins),
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Predict hazard logits for each time bin.
        
        Args:
            x: Patient embedding of shape (B, d_in)
        
        Returns:
            Hazard logits of shape (B, n_bins)
        """
        return self.head(x)
    
    def hazard(self, x: torch.Tensor) -> torch.Tensor:
        """Get hazard probabilities."""
        return torch.sigmoid(self.forward(x))
    
    def survival(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get survival probabilities S(t) = prod(1 - h(t)).
        
        Args:
            x: Patient embedding of shape (B, d_in)
        
        Returns:
            Survival probabilities of shape (B, n_bins)
        """
        h = self.hazard(x)
        return torch.cumprod(1 - h, dim=1)
    
    def risk_score(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get scalar risk score (negative mean survival).
        
        Args:
            x: Patient embedding of shape (B, d_in)
        
        Returns:
            Risk scores of shape (B,)
        """
        surv = self.survival(x)
        return -surv.mean(dim=1)


class CoxLoss(nn.Module):
    """
    Cox Proportional Hazards Loss (Negative Partial Log Likelihood).
    
    The standard loss for survival analysis that handles censoring.
    
    Args:
        reduction: How to reduce the loss ('mean' or 'sum')
    
    Reference:
        Cox, D.R. "Regression Models and Life-Tables" (1972)
    """
    
    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction
        
    def forward(
        self, 
        risk: torch.Tensor, 
        times: torch.Tensor, 
        events: torch.Tensor
    ) -> torch.Tensor:
        """
        Compute Cox partial likelihood loss.
        
        Args:
            risk: Predicted risk scores of shape (B,)
            times: Survival times of shape (B,)
            events: Event indicators of shape (B,) (1=event, 0=censored)
        
        Returns:
            Scalar loss value
        """
        # Sort by descending time
        order = torch.argsort(times, descending=True)
        risk = risk[order]
        events = events[order]
        
        # Log cumulative sum of exp(risk) for risk set
        log_risk = torch.logcumsumexp(risk, dim=0)
        
        # Partial likelihood for uncensored observations
        uncensored = risk - log_risk
        
        # Negative log likelihood
        n_events = events.sum().clamp(min=1)
        nll = -(uncensored * events).sum()
        
        if self.reduction == "mean":
            return nll / n_events
        return nll


class StratifiedCoxLoss(nn.Module):
    """
    Stratified Cox Loss for multi-cancer survival prediction.
    
    Computes Cox loss within each cancer type to prevent cross-cancer
    confounding, then combines with optional pan-cancer term.
    
    Args:
        min_group_size: Minimum patients per cancer for stratified term
        pan_weight: Weight for pan-cancer term (0 = pure stratified)
    """
    
    def __init__(
        self, 
        min_group_size: int = 5,
        pan_weight: float = 0.3
    ):
        super().__init__()
        self.min_group_size = min_group_size
        self.pan_weight = pan_weight
        self.cox_loss = CoxLoss(reduction="mean")
        
    def forward(
        self,
        risk: torch.Tensor,
        times: torch.Tensor,
        events: torch.Tensor,
        cancer_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute stratified Cox loss.
        
        Args:
            risk: Predicted risk scores of shape (B,)
            times: Survival times of shape (B,)
            events: Event indicators of shape (B,)
            cancer_ids: Cancer type IDs of shape (B,)
        
        Returns:
            Scalar loss value
        """
        # Pan-cancer term
        pan_loss = self.cox_loss(risk, times, events)
        
        # Stratified term
        strat_losses = []
        for cid in torch.unique(cancer_ids):
            mask = cancer_ids == cid
            if mask.sum() >= self.min_group_size and events[mask].sum() >= 1:
                strat_losses.append(
                    self.cox_loss(risk[mask], times[mask], events[mask])
                )
        
        if strat_losses:
            strat_loss = torch.stack(strat_losses).mean()
            return self.pan_weight * pan_loss + (1 - self.pan_weight) * strat_loss
        
        return pan_loss


class DiscreteTimeLoss(nn.Module):
    """
    Negative log-likelihood loss for discrete-time survival.
    
    Args:
        reduction: How to reduce the loss
    """
    
    def __init__(self, reduction: str = "mean"):
        super().__init__()
        self.reduction = reduction
        
    def forward(
        self,
        hazard_logits: torch.Tensor,
        bin_idx: torch.Tensor,
        event_in_bin: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute discrete-time NLL.
        
        Args:
            hazard_logits: Predicted hazard logits of shape (B, n_bins)
            bin_idx: Time bin index for each patient of shape (B,)
            event_in_bin: Whether event occurred in that bin of shape (B,)
        
        Returns:
            Scalar loss value
        """
        B, n_bins = hazard_logits.shape
        device = hazard_logits.device
        
        # Create mask for bins before event/censoring
        bin_range = torch.arange(n_bins, device=device).unsqueeze(0)
        mask_before = bin_range < bin_idx.unsqueeze(1)
        mask_at = bin_range == bin_idx.unsqueeze(1)
        
        # Log survival before event bin
        log_surv = F.logsigmoid(-hazard_logits)
        loss_before = -(log_surv * mask_before.float()).sum(dim=1)
        
        # Log hazard at event bin (only for events)
        log_haz = F.logsigmoid(hazard_logits)
        loss_at_event = -(log_haz * mask_at.float() * event_in_bin.unsqueeze(1)).sum(dim=1)
        
        # Log survival at censoring bin (only for censored)
        loss_at_censor = -(log_surv * mask_at.float() * (1 - event_in_bin).unsqueeze(1)).sum(dim=1)
        
        loss = loss_before + loss_at_event + loss_at_censor
        
        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()


def discretize_survival(
    times: np.ndarray,
    events: np.ndarray,
    n_bins: int = 10,
    scheme: str = "quantile",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Discretize continuous survival times into bins.
    
    Args:
        times: Survival times
        events: Event indicators
        n_bins: Number of time bins
        scheme: Binning scheme ('quantile' or 'uniform')
    
    Returns:
        Tuple of (bin_indices, event_in_bin, time_breaks)
    """
    if scheme == "quantile":
        # Use quantiles of event times for breaks
        event_times = times[events == 1]
        if len(event_times) < n_bins:
            breaks = np.linspace(0, times.max(), n_bins + 1)
        else:
            breaks = np.quantile(event_times, np.linspace(0, 1, n_bins + 1))
    else:
        breaks = np.linspace(0, times.max(), n_bins + 1)
    
    # Ensure unique breaks
    breaks = np.unique(breaks)
    if len(breaks) < n_bins + 1:
        breaks = np.linspace(0, times.max(), n_bins + 1)
    
    # Assign to bins
    bin_idx = np.digitize(times, breaks[1:-1])
    bin_idx = np.clip(bin_idx, 0, n_bins - 1)
    
    # Event in bin (1 if event occurred, 0 if censored)
    event_in_bin = events.astype(np.float32)
    
    return bin_idx, event_in_bin, breaks
