"""
Feature Encoders - Extracted from currentimp.py
================================================

Word-for-word extraction of encoder components.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


# ==============================================================================
# FIX #3: Improved Value Encoder
# ==============================================================================

class ImprovedValueEncoder(nn.Module):
    """
    Better feature encoding with:
    - Learned feature-wise scales and biases
    - Deeper network for feature interactions
    - Better handling of missing values
    """
    
    def __init__(self, max_features, d_out=64, name=""):
        super().__init__()
        self.max_features = max_features
        self.name = name
        
        # Learnable per-feature transformations
        self.feature_scales = nn.Parameter(torch.ones(1, max_features))
        self.feature_biases = nn.Parameter(torch.zeros(1, max_features))
        
        # Deeper encoder with residual connection
        self.encoder = nn.Sequential(
            nn.Linear(max_features, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, d_out)
        )
        
        # Running statistics for normalization
        self.register_buffer('running_mean', torch.zeros(1, max_features))
        self.register_buffer('running_std', torch.ones(1, max_features))
        self.register_buffer('n_seen', torch.zeros(1, max_features))
        self.momentum = 0.1
    
    def forward(self, x, training=True):
        """
        Args:
            x: [B, F] where F <= max_features, can contain NaN
        Returns:
            [B, d_out]
        """
        is_nan = torch.isnan(x)
        x_clean = torch.where(is_nan, torch.tensor(0.0, device=x.device), x)
        
        B, n_features = x.shape
        
        # §FIX: Ensure buffers exist (can be missing after deep copy in TTT)
        if not hasattr(self, 'n_seen') or self.n_seen is None:
            self.register_buffer('n_seen', torch.zeros(1, self.max_features, device=x.device))
        if not hasattr(self, 'running_mean') or self.running_mean is None:
            self.register_buffer('running_mean', torch.zeros(1, self.max_features, device=x.device))
        if not hasattr(self, 'running_std') or self.running_std is None:
            self.register_buffer('running_std', torch.ones(1, self.max_features, device=x.device))
        
        # Update running statistics (only on valid data, skip in eval/TTT mode)
        if training and self.training:
            has_valid = ~is_nan  # [B, F]
            
            for b in range(B):
                valid_mask = has_valid[b]  # [F]
                if valid_mask.any():
                    valid_data = x_clean[b][valid_mask]
                    valid_indices = torch.where(valid_mask)[0]
                    
                    for i, idx in enumerate(valid_indices):
                        if idx >= self.n_seen.shape[1]:
                            continue  # Skip if index out of bounds
                        val = valid_data[i]
                        
                        if self.n_seen[0, idx] == 0:
                            self.running_mean[0, idx] = val
                            self.running_std[0, idx] = 1.0
                        else:
                            self.running_mean[0, idx] = (
                                (1 - self.momentum) * self.running_mean[0, idx] + 
                                self.momentum * val
                            )
                            # Simple running std update
                            diff = (val - self.running_mean[0, idx]).abs()
                            self.running_std[0, idx] = (
                                (1 - self.momentum) * self.running_std[0, idx] + 
                                self.momentum * diff
                            )
                        
                        self.n_seen[0, idx] += 1
        
        # Normalize
        mean = self.running_mean[:, :n_features]
        std = self.running_std[:, :n_features].clamp(min=1e-6)
        x_norm = (x_clean - mean) / std
        
        # Apply learned transformations
        x_scaled = x_norm * self.feature_scales[:, :n_features]
        x_scaled = x_scaled + self.feature_biases[:, :n_features]
        
        # Pad to max_features
        if n_features < self.max_features:
            padding = torch.zeros(B, self.max_features - n_features, device=x.device)
            x_scaled = torch.cat([x_scaled, padding], dim=1)
        
        # Mask missing values with large negative (for gating)
        if n_features < self.max_features:
            is_nan_full = torch.cat([
                is_nan, 
                torch.ones(B, self.max_features - n_features, dtype=torch.bool, device=x.device)
            ], dim=1)
        else:
            is_nan_full = is_nan
        
        x_scaled = torch.where(is_nan_full, torch.tensor(-10.0, device=x.device), x_scaled)
        
        # Encode
        return self.encoder(x_scaled)


# ==============================================================================
# FIX #4: Improved WSI Encoder
# ==============================================================================

class ImprovedWSIEncoder(nn.Module):
    """
    Multi-head attention pooling with quality gating to replace simple averaging.
    """
    def __init__(self, tile_dim=1536, d_out=128, n_heads=4):
        super().__init__()
        
        # 1. Project raw tile features
        self.proj = nn.Sequential(
            nn.Linear(tile_dim, 512),
            nn.LayerNorm(512),
            nn.ReLU()
        )
        
        # 2. Multi-head attention for spatial pooling
        self.attn = nn.MultiheadAttention(512, n_heads, batch_first=True, dropout=0.1)
        
        # 3. Learnable query token (The "Reader")
        # Represents "What features am I looking for in this slide?"
        self.query = nn.Parameter(torch.randn(1, 1, 512))
        
        # 4. Quality gating (Identifies uninformative/blurry tiles)
        self.gate = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
            nn.Sigmoid()
        )
        
        # 5. Final projection to transformer dimension
        self.to_latent = nn.Linear(512, d_out)

    def forward(self, tiles):
        """
        Args:
            tiles: [n_tiles, tile_dim] (for single patient) 
                   OR [Batch, n_tiles, tile_dim]
        """
        # Handle empty input
        if tiles is None or tiles.numel() == 0:
            return torch.zeros(self.to_latent.out_features, device=tiles.device)
        
        # Support Batch dimension if present (B, N, D) -> (B*N, D)
        # Your current tokenizer might be iterating per patient, or batching.
        # This implementation supports [Batch, Tiles, Dim]
        
        if tiles.dim() == 2:
            tiles = tiles.unsqueeze(0) # Add batch dim [1, N, D]
            
        B, N, D = tiles.shape
        
        # 1. Project
        h = self.proj(tiles)  # [B, N, 512]
        
        # 2. Quality Gating
        # Reweight tiles based on "informativeness"
        quality_scores = self.gate(h) # [B, N, 1]
        h = h * quality_scores
        
        # 3. Attention Pooling
        # Query expanded to batch size
        q = self.query.expand(B, 1, -1) # [B, 1, 512]
        
        # Q=Learned Vector, K=Tiles, V=Tiles
        pooled, _ = self.attn(q, h, h) # [B, 1, 512]
        pooled = pooled.squeeze(1)     # [B, 512]
        
        # 4. Final Projection
        return self.to_latent(pooled)  # [B, d_latent]
