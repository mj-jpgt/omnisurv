"""
Self-Supervised and Regularization Losses
==========================================

Loss functions for pretraining and preventing representation collapse.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class VICRegLoss(nn.Module):
    """
    Variance-Invariance-Covariance Regularization Loss.
    
    Prevents embedding collapse by enforcing:
    - Invariance: Similar inputs produce similar embeddings
    - Variance: Each dimension has sufficient variance
    - Covariance: Dimensions are decorrelated
    
    Args:
        sim_weight: Weight for similarity/invariance term
        var_weight: Weight for variance term
        cov_weight: Weight for covariance term
        gamma: Target standard deviation for variance term
    
    Reference:
        Bardes et al. "VICReg: Variance-Invariance-Covariance Regularization" (2022)
    """
    
    def __init__(
        self,
        sim_weight: float = 25.0,
        var_weight: float = 25.0,
        cov_weight: float = 1.0,
        gamma: float = 1.0,
    ):
        super().__init__()
        self.sim_weight = sim_weight
        self.var_weight = var_weight
        self.cov_weight = cov_weight
        self.gamma = gamma
        
    def forward(
        self, 
        z1: torch.Tensor, 
        z2: torch.Tensor
    ) -> dict:
        """
        Compute VICReg loss between two views.
        
        Args:
            z1: First view embeddings of shape (B, D)
            z2: Second view embeddings of shape (B, D)
        
        Returns:
            Dictionary with total loss and individual components
        """
        B, D = z1.shape
        
        # Invariance loss (MSE between views)
        sim_loss = F.mse_loss(z1, z2)
        
        # Variance loss (push std towards gamma)
        std1 = torch.sqrt(z1.var(dim=0) + 1e-4)
        std2 = torch.sqrt(z2.var(dim=0) + 1e-4)
        var_loss = (F.relu(self.gamma - std1).mean() + 
                    F.relu(self.gamma - std2).mean()) / 2
        
        # Covariance loss (decorrelate dimensions)
        z1_centered = z1 - z1.mean(dim=0)
        z2_centered = z2 - z2.mean(dim=0)
        cov1 = (z1_centered.T @ z1_centered) / (B - 1)
        cov2 = (z2_centered.T @ z2_centered) / (B - 1)
        
        # Off-diagonal elements
        off_diag1 = cov1.pow(2).sum() - cov1.diag().pow(2).sum()
        off_diag2 = cov2.pow(2).sum() - cov2.diag().pow(2).sum()
        cov_loss = (off_diag1 + off_diag2) / (2 * D)
        
        total = (self.sim_weight * sim_loss + 
                 self.var_weight * var_loss + 
                 self.cov_weight * cov_loss)
        
        return {
            "loss": total,
            "sim_loss": sim_loss.item(),
            "var_loss": var_loss.item(),
            "cov_loss": cov_loss.item(),
        }


class InfoNCELoss(nn.Module):
    """
    InfoNCE contrastive loss with learnable temperature.
    
    Pulls positive pairs together and pushes negative pairs apart
    in the embedding space.
    
    Args:
        init_temp: Initial temperature value
        learnable_temp: Whether temperature is learnable
        l2_reg: L2 regularization weight
    
    Reference:
        Oord et al. "Representation Learning with Contrastive Predictive Coding" (2018)
    """
    
    def __init__(
        self,
        init_temp: float = 0.07,
        learnable_temp: bool = True,
        l2_reg: float = 0.001,
    ):
        super().__init__()
        self.l2_reg = l2_reg
        
        if learnable_temp:
            self.log_temp = nn.Parameter(torch.tensor(init_temp).log())
        else:
            self.register_buffer("log_temp", torch.tensor(init_temp).log())
            
    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temp.exp().clamp(min=0.01, max=1.0)
    
    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Compute InfoNCE loss.
        
        Args:
            z1: First view embeddings of shape (B, D)
            z2: Second view embeddings of shape (B, D)
            labels: Optional labels for supervised contrastive
        
        Returns:
            Scalar loss value
        """
        B = z1.shape[0]
        
        # L2 normalize
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        
        # Similarity matrix
        sim = torch.mm(z1, z2.T) / self.temperature
        
        # Labels: diagonal is positive
        if labels is None:
            labels = torch.arange(B, device=z1.device)
        
        # Cross entropy loss
        loss = F.cross_entropy(sim, labels)
        
        # L2 regularization on embeddings
        if self.l2_reg > 0:
            loss = loss + self.l2_reg * (z1.pow(2).mean() + z2.pow(2).mean())
        
        return loss


class ConsistencyLoss(nn.Module):
    """
    Consistency loss under augmentation/dropout.
    
    Two augmented views of the same patient should produce similar embeddings.
    
    Args:
        similarity: Similarity metric ('cosine' or 'mse')
    """
    
    def __init__(self, similarity: str = "cosine"):
        super().__init__()
        self.similarity = similarity
        
    def forward(self, h1: torch.Tensor, h2: torch.Tensor) -> torch.Tensor:
        """
        Compute consistency loss.
        
        Args:
            h1: First view embeddings of shape (B, D)
            h2: Second view embeddings of shape (B, D)
        
        Returns:
            Scalar loss value
        """
        if self.similarity == "cosine":
            h1 = F.normalize(h1, dim=-1)
            h2 = F.normalize(h2, dim=-1)
            return (1.0 - (h1 * h2).sum(dim=-1)).mean()
        else:
            return F.mse_loss(h1, h2)


class MaskedLatentPrediction(nn.Module):
    """
    JEPA-style masked latent prediction.
    
    Predict masked modality embeddings from unmasked context,
    operating in latent space rather than input space.
    
    Args:
        d_model: Embedding dimension
        n_modalities: Number of modalities
    
    Reference:
        Assran et al. "Self-Supervised Learning from Images with a Joint-Embedding 
        Predictive Architecture" (2023)
    """
    
    def __init__(self, d_model: int = 128, n_modalities: int = 6):
        super().__init__()
        self.d_model = d_model
        self.n_modalities = n_modalities
        
        # Predictor network
        self.predictor = nn.Sequential(
            nn.Linear(d_model * (n_modalities - 1), d_model * 2),
            nn.LayerNorm(d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        
    def forward(
        self,
        tokens: torch.Tensor,
        mask_idx: int,
    ) -> torch.Tensor:
        """
        Predict masked token from context.
        
        Args:
            tokens: All modality tokens of shape (B, n_modalities, d_model)
            mask_idx: Index of token to predict
        
        Returns:
            MSE loss between prediction and target
        """
        B, M, D = tokens.shape
        
        # Get target (with stop gradient)
        target = tokens[:, mask_idx].detach()
        
        # Get context (all except masked)
        context_idx = [i for i in range(M) if i != mask_idx]
        context = tokens[:, context_idx].reshape(B, -1)
        
        # Predict
        pred = self.predictor(context)
        
        return F.mse_loss(pred, target)


class CrossModalCompletion(nn.Module):
    """
    Cross-modal completion loss.
    
    Predict one modality's embedding from all other modalities,
    encouraging the model to learn cross-modal relationships.
    
    Args:
        d_model: Embedding dimension
        modality_names: List of modality names
    """
    
    def __init__(
        self,
        d_model: int = 128,
        modality_names: list = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.modality_names = modality_names or [
            "wsi", "clinical", "rna", "cnv", "snv", "text"
        ]
        n_mod = len(self.modality_names)
        
        # Per-modality predictors
        self.predictors = nn.ModuleDict({
            name: nn.Sequential(
                nn.Linear(d_model * (n_mod - 1), d_model * 2),
                nn.GELU(),
                nn.Linear(d_model * 2, d_model),
            )
            for name in self.modality_names
        })
        
    def forward(
        self,
        token_dict: dict,
        mask: Optional[dict] = None,
    ) -> torch.Tensor:
        """
        Compute cross-modal completion loss.
        
        Args:
            token_dict: Dictionary mapping modality names to embeddings
            mask: Optional dictionary of missing modality masks
        
        Returns:
            Mean completion loss across modalities
        """
        losses = []
        
        for target_name in self.modality_names:
            if target_name not in token_dict:
                continue
            
            target = token_dict[target_name].detach()
            
            # Skip if masked/missing
            if mask is not None and mask.get(target_name, False):
                continue
            
            # Gather context
            context_parts = []
            for name in self.modality_names:
                if name != target_name and name in token_dict:
                    context_parts.append(token_dict[name])
            
            if not context_parts:
                continue
            
            context = torch.cat(context_parts, dim=-1)
            
            # Pad if needed
            expected_dim = self.d_model * (len(self.modality_names) - 1)
            if context.shape[-1] < expected_dim:
                context = F.pad(context, (0, expected_dim - context.shape[-1]))
            
            pred = self.predictors[target_name](context)
            losses.append(F.mse_loss(pred, target))
        
        if losses:
            return torch.stack(losses).mean()
        return torch.tensor(0.0, device=next(self.parameters()).device)


class SpectralFloorLoss(nn.Module):
    """
    Spectral floor regularization to prevent rank collapse.
    
    Pushes the smallest eigenvalues of the covariance matrix above a threshold,
    ensuring the representation uses all available dimensions.
    
    Args:
        floor: Minimum eigenvalue target
    """
    
    def __init__(self, floor: float = 0.01):
        super().__init__()
        self.floor = floor
        
    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        """
        Compute spectral floor loss.
        
        Args:
            embeddings: Batch embeddings of shape (B, D)
        
        Returns:
            Scalar loss value
        """
        # Center
        centered = embeddings - embeddings.mean(dim=0, keepdim=True)
        
        # Covariance
        B = embeddings.shape[0]
        cov = (centered.T @ centered) / (B - 1)
        
        # Eigenvalues
        eigenvalues = torch.linalg.eigvalsh(cov)
        
        # Push small eigenvalues up
        loss = F.relu(self.floor - eigenvalues).mean()
        
        return loss


class ModalityVarianceLoss(nn.Module):
    """
    Per-modality variance floor loss.
    
    Ensures each modality encoder produces embeddings with sufficient variance,
    preventing modality collapse where some modalities are ignored.
    
    Args:
        floor: Minimum variance target per modality
    """
    
    def __init__(self, floor: float = 0.1):
        super().__init__()
        self.floor = floor
        
    def forward(self, modality_tokens: dict) -> torch.Tensor:
        """
        Compute modality variance loss.
        
        Args:
            modality_tokens: Dictionary mapping modality names to embeddings
        
        Returns:
            Scalar loss value
        """
        losses = []
        
        for name, tokens in modality_tokens.items():
            if tokens is None or tokens.numel() == 0:
                continue
            
            # Per-dimension variance
            var = tokens.var(dim=0).mean()
            losses.append(F.relu(self.floor - var))
        
        if losses:
            return torch.stack(losses).sum()
        return torch.tensor(0.0)
