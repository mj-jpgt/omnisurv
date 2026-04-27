"""
Feature Encoders
================

Encoders for different modalities: clinical, genomic, and WSI.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class ImprovedValueEncoder(nn.Module):
    """
    Encoder for tabular features (clinical, RNA, CNV, SNV).
    
    Features:
    - Learned feature-wise scales and biases
    - Robust NaN handling with learned imputation
    - Residual connections
    - Dropout for regularization
    
    Args:
        max_features: Maximum number of input features
        d_out: Output embedding dimension
        dropout: Dropout rate
        name: Encoder name for debugging
    """
    
    def __init__(
        self, 
        max_features: int = 100, 
        d_out: int = 128, 
        dropout: float = 0.1,
        name: str = "value_encoder"
    ):
        super().__init__()
        self.max_features = max_features
        self.d_out = d_out
        self.name = name
        
        # Learned normalization parameters
        self.scale = nn.Parameter(torch.ones(max_features))
        self.bias = nn.Parameter(torch.zeros(max_features))
        
        # Learned imputation values for NaN
        self.impute_values = nn.Parameter(torch.zeros(max_features))
        
        # Main encoding network
        self.encoder = nn.Sequential(
            nn.Linear(max_features, d_out * 2),
            nn.LayerNorm(d_out * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_out * 2, d_out),
            nn.LayerNorm(d_out),
        )
        
        # Residual projection if dimensions differ
        self.residual_proj = nn.Linear(max_features, d_out) if max_features != d_out else None
        
    def forward(self, x: torch.Tensor, training: Optional[bool] = None) -> torch.Tensor:
        """
        Encode tabular features.
        
        Args:
            x: Input tensor of shape (B, F) where F <= max_features
            training: Override training mode (uses self.training if None)
        
        Returns:
            Encoded tensor of shape (B, d_out)
        """
        B, F = x.shape
        
        # Pad if needed
        if F < self.max_features:
            x = F.pad(x, (0, self.max_features - F))
        elif F > self.max_features:
            x = x[:, :self.max_features]
        
        # Handle NaN values
        nan_mask = torch.isnan(x)
        if nan_mask.any():
            x = torch.where(nan_mask, self.impute_values.expand(B, -1), x)
        
        # Apply learned normalization
        x = x * self.scale + self.bias
        
        # Encode
        h = self.encoder(x)
        
        # Residual connection
        if self.residual_proj is not None:
            x_proj = self.residual_proj(x * self.scale + self.bias)
            h = h + 0.1 * x_proj
        
        return h


class ImprovedWSIEncoder(nn.Module):
    """
    Multi-head attention pooling encoder for whole-slide images.
    
    Takes tile embeddings and produces a single patient-level embedding
    using attention-based pooling with quality gating.
    
    Args:
        tile_dim: Dimension of input tile embeddings (e.g., 1536 for H-optimus-0)
        d_out: Output embedding dimension
        n_heads: Number of attention heads
        dropout: Dropout rate
    """
    
    def __init__(
        self, 
        tile_dim: int = 1536, 
        d_out: int = 128, 
        n_heads: int = 4,
        dropout: float = 0.1
    ):
        super().__init__()
        self.tile_dim = tile_dim
        self.d_out = d_out
        self.n_heads = n_heads
        
        # Project tiles to internal dimension
        self.tile_proj = nn.Linear(tile_dim, d_out * 2)
        
        # Quality gating network (learns to downweight artifacts)
        self.quality_gate = nn.Sequential(
            nn.Linear(d_out * 2, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid(),
        )
        
        # Multi-head attention for pooling
        self.attention = nn.MultiheadAttention(
            embed_dim=d_out * 2,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        
        # Learnable query for attention pooling
        self.pool_query = nn.Parameter(torch.randn(1, 1, d_out * 2))
        
        # Final projection
        self.output_proj = nn.Sequential(
            nn.Linear(d_out * 2, d_out),
            nn.LayerNorm(d_out),
        )
        
    def forward(self, tiles: torch.Tensor) -> torch.Tensor:
        """
        Encode WSI tiles into patient embedding.
        
        Args:
            tiles: Tile embeddings of shape (B, T, tile_dim) or (T, tile_dim)
        
        Returns:
            Patient embedding of shape (B, d_out)
        """
        # Handle single sample case
        if tiles.dim() == 2:
            tiles = tiles.unsqueeze(0)
        
        B, T, D = tiles.shape
        
        # Project tiles
        h = self.tile_proj(tiles)  # (B, T, d_out*2)
        
        # Quality gating
        quality = self.quality_gate(h)  # (B, T, 1)
        h = h * quality
        
        # Attention pooling
        query = self.pool_query.expand(B, -1, -1)  # (B, 1, d_out*2)
        pooled, _ = self.attention(query, h, h)  # (B, 1, d_out*2)
        
        # Final projection
        out = self.output_proj(pooled.squeeze(1))  # (B, d_out)
        
        return out


class GatedFusion(nn.Module):
    """
    Gated fusion for combining multiple modality embeddings.
    
    Uses learned gates to weight each modality's contribution.
    
    Args:
        d_model: Embedding dimension
        n_modalities: Number of modalities to fuse
    """
    
    def __init__(self, d_model: int = 128, n_modalities: int = 6):
        super().__init__()
        self.d_model = d_model
        self.n_modalities = n_modalities
        
        # Gate network
        self.gate = nn.Sequential(
            nn.Linear(d_model * n_modalities, d_model),
            nn.GELU(),
            nn.Linear(d_model, n_modalities),
            nn.Softmax(dim=-1),
        )
        
    def forward(self, modality_embeddings: torch.Tensor) -> torch.Tensor:
        """
        Fuse modality embeddings.
        
        Args:
            modality_embeddings: Tensor of shape (B, n_modalities, d_model)
        
        Returns:
            Fused embedding of shape (B, d_model)
        """
        B, M, D = modality_embeddings.shape
        
        # Compute gates
        flat = modality_embeddings.view(B, -1)
        gates = self.gate(flat)  # (B, M)
        
        # Weighted sum
        fused = (modality_embeddings * gates.unsqueeze(-1)).sum(dim=1)
        
        return fused
