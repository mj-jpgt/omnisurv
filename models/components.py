"""
Model Components
=================

Auxiliary components for the foundation model including attention blocks,
variance controllers, and modality discriminators.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class CancerConditionedBlock(nn.Module):
    """
    Transformer block with cancer-conditioned cross-attention.
    
    Uses the cancer context token as query to attend over modality tokens,
    enabling cancer-specific feature weighting.
    
    Args:
        d_model: Model dimension
        n_heads: Number of attention heads
        dropout: Dropout rate
        dim_feedforward: Feedforward dimension (default: 4 * d_model)
    """
    
    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        dropout: float = 0.1,
        dim_feedforward: Optional[int] = None,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        dim_feedforward = dim_feedforward or d_model * 4
        
        # Self-attention
        self.self_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        
        # Cross-attention (context queries modalities)
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout, batch_first=True
        )
        self.norm2 = nn.LayerNorm(d_model)
        
        # Feedforward
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )
        self.norm3 = nn.LayerNorm(d_model)
        
    def forward(
        self,
        tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through the block.
        
        Args:
            tokens: Input tokens of shape (B, S, D) where S includes context + modalities
            key_padding_mask: Boolean mask of shape (B, S), True = masked
        
        Returns:
            Tuple of (output_tokens, self_attn_weights, cross_attn_weights)
        """
        # Self-attention over all tokens
        residual = tokens
        tokens_norm = self.norm1(tokens)
        
        # Safe attention mask
        if key_padding_mask is not None:
            # Ensure at least one token is unmasked
            all_masked = key_padding_mask.all(dim=1)
            if all_masked.any():
                key_padding_mask = key_padding_mask.clone()
                key_padding_mask[all_masked, 0] = False
        
        attn_out, self_attn_weights = self.self_attn(
            tokens_norm, tokens_norm, tokens_norm,
            key_padding_mask=key_padding_mask,
        )
        tokens = residual + attn_out
        
        # Cross-attention: context (token 0) queries modalities (tokens 1:)
        residual = tokens
        tokens_norm = self.norm2(tokens)
        
        context = tokens_norm[:, :1]  # (B, 1, D)
        modalities = tokens_norm[:, 1:]  # (B, S-1, D)
        
        mod_mask = key_padding_mask[:, 1:] if key_padding_mask is not None else None
        
        cross_out, cross_attn_weights = self.cross_attn(
            context, modalities, modalities,
            key_padding_mask=mod_mask,
        )
        
        # Update context token only
        tokens = tokens.clone()
        tokens[:, 0] = tokens[:, 0] + cross_out.squeeze(1)
        
        # Feedforward
        residual = tokens
        tokens = residual + self.ffn(self.norm3(tokens))
        
        return tokens, self_attn_weights, cross_attn_weights


class AdaptiveVarianceController(nn.Module):
    """
    Learnable per-dimension gain for variance control.
    
    Decouples backbone internal scale from output embedding scale,
    preventing scale collapse by giving the optimizer a direct path
    to adjust per-dimension variance.
    
    Args:
        d_model: Embedding dimension
        init_gain: Initial gain value (log scale)
        max_log_gain: Maximum absolute log gain
    
    Reference:
        Inspired by adaptive normalization techniques and VICReg variance term.
    """
    
    def __init__(
        self,
        d_model: int = 128,
        init_gain: float = 0.0,
        max_log_gain: float = 3.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_log_gain = max_log_gain
        
        # Learnable log-gain (initialized to 0 = gain of 1)
        self.log_gain = nn.Parameter(torch.full((d_model,), init_gain))
        
        # EMA tracking for diagnostics
        self.register_buffer("ema_var", torch.ones(d_model))
        self.ema_momentum = 0.99
        
    @property
    def gain(self) -> torch.Tensor:
        """Get clamped gain values."""
        return torch.exp(self.log_gain.clamp(-self.max_log_gain, self.max_log_gain))
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply adaptive gain.
        
        Args:
            x: Input tensor of shape (..., d_model)
        
        Returns:
            Scaled tensor of same shape
        """
        # Update EMA variance tracking
        if self.training:
            with torch.no_grad():
                batch_var = x.var(dim=0) if x.dim() == 2 else x.reshape(-1, self.d_model).var(dim=0)
                self.ema_var = self.ema_momentum * self.ema_var + (1 - self.ema_momentum) * batch_var
        
        return x * self.gain
    
    def get_diagnostics(self) -> dict:
        """Get diagnostic information."""
        gain = self.gain.detach()
        return {
            "gain_min": float(gain.min()),
            "gain_max": float(gain.max()),
            "gain_mean": float(gain.mean()),
            "gain_std": float(gain.std()),
            "ema_var_min": float(self.ema_var.min()),
            "ema_var_mean": float(self.ema_var.mean()),
        }


class _GradReverse(torch.autograd.Function):
    """
    Gradient Reversal Layer (GRL).
    
    Forward: identity
    Backward: negate gradients and scale by lambda
    
    Reference:
        Ganin & Lempitsky "Domain-Adversarial Training of Neural Networks" (2015)
    """
    
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.clone()
    
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    """Apply gradient reversal."""
    return _GradReverse.apply(x, lambd)


class ModalityDiscriminator(nn.Module):
    """
    EBR-style modality discriminator for preventing representation collapse.
    
    Tries to predict which modality an embedding came from. The gradient
    reversal layer makes the encoder produce modality-agnostic representations.
    
    Args:
        d_model: Embedding dimension
        n_modalities: Number of modalities to discriminate
        hidden_mult: Hidden layer size multiplier
        grl_lambda: Gradient reversal strength
    
    Reference:
        Chaudhuri et al. "A Closer Look at Multimodal Representation Collapse" (ICML 2025)
    """
    
    def __init__(
        self,
        d_model: int = 128,
        n_modalities: int = 6,
        hidden_mult: int = 2,
        grl_lambda: float = 1.0,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_modalities = n_modalities
        self.grl_lambda = grl_lambda
        
        hidden_dim = d_model * hidden_mult
        self.discriminator = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, n_modalities),
        )
        
        self._active = False
        self._patience_counter = 0
        
    def forward(
        self,
        embeddings: torch.Tensor,
        modality_labels: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute discriminator loss with gradient reversal.
        
        Args:
            embeddings: Modality embeddings of shape (B, D)
            modality_labels: Ground truth modality indices of shape (B,)
        
        Returns:
            Cross-entropy loss
        """
        if not self._active:
            return torch.tensor(0.0, device=embeddings.device)
        
        # Apply gradient reversal
        reversed_emb = grad_reverse(embeddings, self.grl_lambda)
        
        # Predict modality
        logits = self.discriminator(reversed_emb)
        
        return F.cross_entropy(logits, modality_labels)
    
    def check_and_activate(
        self,
        per_modality_vars: dict,
        threshold: float = 0.1,
        patience: int = 3,
    ) -> bool:
        """
        Check if EBR should activate based on modality variance.
        
        Args:
            per_modality_vars: Dictionary of per-modality variance values
            threshold: Variance threshold for activation
            patience: Epochs below threshold before activation
        
        Returns:
            Whether EBR is now active
        """
        # Check if any modality is below threshold
        any_collapsed = any(v < threshold for v in per_modality_vars.values())
        
        if any_collapsed:
            self._patience_counter += 1
            if self._patience_counter >= patience:
                self._active = True
                print(f"EBR activated: modality variances = {per_modality_vars}")
        else:
            self._patience_counter = 0
        
        return self._active
    
    def force_activate(self) -> None:
        """Force EBR activation."""
        self._active = True
        print("EBR force-activated")
    
    @property
    def is_active(self) -> bool:
        return self._active


class VICRegProjector(nn.Module):
    """
    Projector head for VICReg loss.
    
    Projects embeddings to a higher-dimensional space where VICReg
    regularization is applied, preventing the regularization from
    conflicting with the main task.
    
    Args:
        d_in: Input dimension
        d_hidden: Hidden dimension
        d_out: Output dimension
    """
    
    def __init__(
        self,
        d_in: int = 128,
        d_hidden: int = 512,
        d_out: int = 512,
    ):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.BatchNorm1d(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_hidden),
            nn.BatchNorm1d(d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, d_out),
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.projector(x)
