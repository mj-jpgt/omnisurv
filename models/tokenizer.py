"""
Semantic Tokenizer
==================

Converts multimodal patient data into a unified token sequence for transformer processing.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Any, Tuple

from omnisurv.models.encoders import ImprovedValueEncoder, ImprovedWSIEncoder


class ContextToken2(nn.Module):
    """
    Cancer context embedding with optional RAG augmentation.
    
    Fuses learned cancer embeddings with offline biology/text embeddings
    from external knowledge bases (MSigDB pathways, driver genes).
    
    Args:
        n_cancers: Number of cancer types
        d_latent: Latent embedding dimension
        bio_dim: Biology RAG embedding dimension
        text_dim: Text RAG embedding dimension
        use_text: Whether to use text embeddings
        use_biology: Whether to use biology embeddings
    """
    
    def __init__(
        self,
        n_cancers: int,
        d_latent: int = 128,
        bio_dim: int = 128,
        text_dim: int = 768,
        use_text: bool = False,
        use_biology: bool = True,
    ):
        super().__init__()
        self.n_cancers = n_cancers
        self.d_latent = d_latent
        self.bio_dim = bio_dim
        self.text_dim = text_dim
        self.use_text = use_text
        self.use_biology = use_biology

        # Base learned embedding
        self._base = nn.Embedding(n_cancers, d_latent)

        # Biology RAG table
        if use_biology:
            self.biology_table = nn.Embedding(n_cancers, bio_dim)
            nn.init.zeros_(self.biology_table.weight)
            self.biology_proj = nn.Linear(bio_dim, d_latent)
            # Gated contribution (starts near-zero)
            self.bio_gate_logit = nn.Parameter(torch.tensor(-3.0))

        # Text RAG table
        if use_text:
            self.text_table = nn.Embedding(n_cancers, text_dim)
            nn.init.zeros_(self.text_table.weight)
            self.text_proj = nn.Linear(text_dim, d_latent)
            self.text_gate_logit = nn.Parameter(torch.tensor(-3.0))

        # Fusion layer
        in_parts = 1
        if use_biology:
            in_parts += 1
        if use_text:
            in_parts += 1
        
        self.fusion = nn.Sequential(
            nn.Linear(d_latent * in_parts, d_latent * 2),
            nn.LayerNorm(d_latent * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_latent * 2, d_latent),
        )
        
        # Residual gate
        self.residual_gate_logit = nn.Parameter(torch.tensor(-1.0))

    @property
    def weight(self) -> torch.Tensor:
        """Expose base weight for compatibility."""
        return self._base.weight

    def forward(self, cancer_type_id: torch.LongTensor) -> torch.Tensor:
        """
        Get cancer context embedding.
        
        Args:
            cancer_type_id: Cancer type indices of shape (B,)
        
        Returns:
            Context embeddings of shape (B, d_latent)
        """
        ids = cancer_type_id.long()
        base = self._base(ids)
        parts = [base]

        if self.use_biology:
            bio = self.biology_proj(self.biology_table(ids))
            bio = torch.sigmoid(self.bio_gate_logit) * bio
            parts.append(bio)

        if self.use_text:
            txt = self.text_proj(self.text_table(ids))
            txt = torch.sigmoid(self.text_gate_logit) * txt
            parts.append(txt)

        fused = self.fusion(torch.cat(parts, dim=-1))
        
        # Residual blend
        r = torch.sigmoid(self.residual_gate_logit)
        return r * fused + (1.0 - r) * base

    @torch.no_grad()
    def load_biology_table_npy(self, npy_path: str) -> None:
        """Load biology RAG embeddings from numpy file."""
        arr = np.load(npy_path)
        if arr.shape[1] != self.bio_dim:
            print(f"Resizing bio table from {self.bio_dim} to {arr.shape[1]}")
            self.biology_table = nn.Embedding(self.n_cancers, arr.shape[1]).to(
                self._base.weight.device
            )
            self.biology_proj = nn.Linear(arr.shape[1], self.d_latent).to(
                self._base.weight.device
            )
            self.bio_dim = arr.shape[1]
        self.biology_table.weight.copy_(torch.from_numpy(arr).float())
        print(f"Loaded Biology RAG: {arr.shape}")

    @torch.no_grad()
    def load_text_table_npy(self, npy_path: str) -> None:
        """Load text RAG embeddings from numpy file."""
        arr = np.load(npy_path)
        if arr.shape[1] != self.text_dim:
            print(f"Resizing text table from {self.text_dim} to {arr.shape[1]}")
            self.text_table = nn.Embedding(self.n_cancers, arr.shape[1]).to(
                self._base.weight.device
            )
            self.text_proj = nn.Linear(arr.shape[1], self.d_latent).to(
                self._base.weight.device
            )
            self.text_dim = arr.shape[1]
        self.text_table.weight.copy_(torch.from_numpy(arr).float())
        print(f"Loaded Text RAG: {arr.shape}")


class SemanticTokenizer(nn.Module):
    """
    Multimodal semantic tokenizer.
    
    Converts heterogeneous patient data (WSI, clinical, genomics, text)
    into a unified sequence of tokens for transformer processing.
    
    Token sequence: [Context, WSI, Clinical, RNA, CNV, SNV, Text]
    
    Args:
        d_latent: Latent embedding dimension
        n_cancers: Number of cancer types
        use_context_token2: Whether to use RAG-augmented context
        context_kwargs: Additional kwargs for ContextToken2
        wsi_tile_dim: WSI tile embedding dimension
    """
    
    def __init__(
        self,
        d_latent: int = 128,
        n_cancers: int = 33,
        use_context_token2: bool = False,
        context_kwargs: Optional[Dict] = None,
        wsi_tile_dim: int = 1536,
    ):
        super().__init__()
        self.d_latent = d_latent
        
        # Context embedding
        if use_context_token2:
            context_kwargs = context_kwargs or {}
            self.cancer_embed = ContextToken2(
                n_cancers=n_cancers, d_latent=d_latent, **context_kwargs
            )
        else:
            self.cancer_embed = nn.Embedding(n_cancers, d_latent)
            
        # Token type embeddings (7 types)
        self.token_type_embed = nn.Embedding(7, d_latent)
        self.unk_cancer = nn.Parameter(torch.randn(1, d_latent))

        # WSI encoder
        self.wsi_encoder = ImprovedWSIEncoder(tile_dim=wsi_tile_dim, d_out=d_latent)

        # Feature encoders
        self.clinical_encoder = ImprovedValueEncoder(
            max_features=156, d_out=d_latent, name="clinical"
        )
        self.rna_encoder = ImprovedValueEncoder(
            max_features=100, d_out=d_latent, name="rna"
        )
        self.cnv_encoder = ImprovedValueEncoder(
            max_features=20, d_out=d_latent, name="cnv"
        )
        self.snv_encoder = ImprovedValueEncoder(
            max_features=20, d_out=d_latent, name="snv"
        )

        # Value projections
        self.clinical_value_proj = nn.Linear(d_latent, d_latent)
        self.rna_value_proj = nn.Linear(d_latent, d_latent)
        self.cnv_value_proj = nn.Linear(d_latent, d_latent)
        self.snv_value_proj = nn.Linear(d_latent, d_latent)

        # Text projection
        self.text_proj = nn.LazyLinear(d_latent)

        # Per-modality LayerNorm (fixes token norm imbalance)
        self.token_norms = nn.ModuleDict({
            "wsi": nn.LayerNorm(d_latent),
            "clinical": nn.LayerNorm(d_latent),
            "rna": nn.LayerNorm(d_latent),
            "cnv": nn.LayerNorm(d_latent),
            "snv": nn.LayerNorm(d_latent),
            "text": nn.LayerNorm(d_latent),
        })

    def _infer_batch_size(self, batch: Dict) -> int:
        """Robustly infer batch size from batch dictionary."""
        for key in ["cancer_type_id", "times", "events"]:
            if key in batch and torch.is_tensor(batch[key]):
                return batch[key].shape[0]
        
        for key in ["clinical", "rna", "cnv", "snv", "text"]:
            val = self._get_tensor(batch, key)
            if val is not None and torch.is_tensor(val):
                return val.shape[0]
        
        wsi = self._canonicalize_wsi(batch)
        if isinstance(wsi, list):
            return len(wsi)
        elif torch.is_tensor(wsi):
            if wsi.dim() == 3:
                return wsi.shape[0]
            if wsi.dim() == 2:
                return 1
        
        return 1

    def _get_tensor(self, batch: Dict, key: str) -> Optional[torch.Tensor]:
        """Extract tensor from batch, handling nested dicts."""
        val = batch.get(key)
        if val is None:
            return None
        if isinstance(val, dict):
            for k in ["features", "normalized", "embeddings"]:
                if k in val and torch.is_tensor(val[k]):
                    return val[k]
        return val if torch.is_tensor(val) else None

    def _canonicalize_wsi(self, batch: Dict) -> Optional[torch.Tensor]:
        """Get WSI tensor from batch."""
        if "wsi" in batch:
            return batch["wsi"]
        if "wsi_tiles" in batch:
            return batch["wsi_tiles"]
        return None

    def _encode_wsi(
        self, 
        wsi_data: Optional[torch.Tensor], 
        batch_size: int, 
        device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode WSI tiles into patient embedding."""
        if wsi_data is None:
            tok = torch.zeros(batch_size, self.d_latent, device=device)
            missing = torch.ones(batch_size, dtype=torch.bool, device=device)
            return tok, missing

        wsi_data = wsi_data.to(device)
        
        # Handle different input shapes
        if wsi_data.dim() == 1:
            wsi_data = wsi_data.unsqueeze(0)
        
        if wsi_data.dim() == 2:
            B_or_T, D = wsi_data.shape
            if B_or_T == batch_size:
                # Already pooled
                missing = (wsi_data.abs().sum(dim=1) == 0)
                return wsi_data, missing
            else:
                # Single sample tiles
                wsi_data = wsi_data.unsqueeze(0)
        
        if wsi_data.dim() == 3:
            B, T, D = wsi_data.shape
            missing = (wsi_data.abs().sum(dim=(1, 2)) == 0)
            tok = self.wsi_encoder(wsi_data)
            return tok, missing
        
        raise ValueError(f"Unsupported WSI shape: {wsi_data.shape}")

    def _encode_feature_modality(
        self,
        data: Optional[torch.Tensor],
        batch_size: int,
        device: torch.device,
        encoder: nn.Module,
        value_proj: nn.Module,
        max_features: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode tabular feature modality."""
        if data is None:
            tok = torch.zeros(batch_size, 1, self.d_latent, device=device)
            mask = torch.ones(batch_size, 1, dtype=torch.bool, device=device)
            return tok, mask

        data = data.to(device)
        if data.dim() == 1:
            data = data.unsqueeze(0)
        
        B, n_feats = data.shape
        
        # Pad or truncate
        if n_feats < max_features:
            data = F.pad(data, (0, max_features - n_feats))
        elif n_feats > max_features:
            data = data[:, :max_features]
        
        encoded = encoder(data)
        tok = value_proj(encoded)
        
        return tok.unsqueeze(1), torch.zeros(batch_size, 1, dtype=torch.bool, device=device)

    def forward(
        self, 
        batch: Dict[str, Any], 
        device: str = "cuda"
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Tokenize multimodal patient data.
        
        Args:
            batch: Dictionary containing patient data
            device: Target device
        
        Returns:
            Tuple of (tokens, mask) where:
            - tokens: (B, S, d_latent) token embeddings
            - mask: (B, S) boolean mask (True = missing)
        """
        batch_size = self._infer_batch_size(batch)
        all_tokens = []
        all_masks = []

        # 1. Cancer context token
        if "cancer_type_id" in batch:
            c_ids = batch["cancer_type_id"].to(device).long()
            ctx = self.cancer_embed(c_ids)
        else:
            ctx = self.unk_cancer.expand(batch_size, -1)
        
        ctx = ctx + self.token_type_embed(torch.tensor(0, device=device))
        all_tokens.append(ctx.unsqueeze(1))
        all_masks.append(torch.zeros(batch_size, 1, dtype=torch.bool, device=device))

        # 2. WSI token
        wsi_data = self._canonicalize_wsi(batch)
        wsi_tok, wsi_missing = self._encode_wsi(wsi_data, batch_size, device)
        wsi_tok = self.token_norms["wsi"](wsi_tok)
        wsi_tok = wsi_tok + self.token_type_embed(torch.tensor(1, device=device))
        
        if wsi_tok.dim() == 2:
            wsi_tok = wsi_tok.unsqueeze(1)
        if wsi_missing.dim() == 1:
            wsi_missing = wsi_missing.unsqueeze(1)
        
        all_tokens.append(wsi_tok)
        all_masks.append(wsi_missing)

        # 3. Clinical token
        clin_data = self._get_tensor(batch, "clinical")
        clin_tok, clin_mask = self._encode_feature_modality(
            clin_data, batch_size, device, 
            self.clinical_encoder, self.clinical_value_proj, 156
        )
        clin_tok = self.token_norms["clinical"](clin_tok)
        clin_tok = clin_tok + self.token_type_embed(torch.tensor(2, device=device))
        all_tokens.append(clin_tok)
        all_masks.append(clin_mask)

        # 4. RNA token
        rna_data = self._get_tensor(batch, "rna")
        rna_tok, rna_mask = self._encode_feature_modality(
            rna_data, batch_size, device,
            self.rna_encoder, self.rna_value_proj, 100
        )
        rna_tok = self.token_norms["rna"](rna_tok)
        rna_tok = rna_tok + self.token_type_embed(torch.tensor(3, device=device))
        all_tokens.append(rna_tok)
        all_masks.append(rna_mask)

        # 5. CNV token
        cnv_data = self._get_tensor(batch, "cnv")
        cnv_tok, cnv_mask = self._encode_feature_modality(
            cnv_data, batch_size, device,
            self.cnv_encoder, self.cnv_value_proj, 20
        )
        cnv_tok = self.token_norms["cnv"](cnv_tok)
        cnv_tok = cnv_tok + self.token_type_embed(torch.tensor(4, device=device))
        all_tokens.append(cnv_tok)
        all_masks.append(cnv_mask)

        # 6. SNV token
        snv_data = self._get_tensor(batch, "snv")
        snv_tok, snv_mask = self._encode_feature_modality(
            snv_data, batch_size, device,
            self.snv_encoder, self.snv_value_proj, 20
        )
        snv_tok = self.token_norms["snv"](snv_tok)
        snv_tok = snv_tok + self.token_type_embed(torch.tensor(5, device=device))
        all_tokens.append(snv_tok)
        all_masks.append(snv_mask)

        # 7. Text token
        text_data = self._get_tensor(batch, "text")
        if text_data is not None:
            text_data = text_data.to(device)
            if text_data.dim() == 1:
                text_data = text_data.unsqueeze(0)
            text_tok = self.text_proj(text_data)
            text_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=device)
        else:
            text_tok = torch.zeros(batch_size, 1, self.d_latent, device=device)
            text_mask = torch.ones(batch_size, 1, dtype=torch.bool, device=device)
        
        text_tok = self.token_norms["text"](text_tok)
        text_tok = text_tok + self.token_type_embed(torch.tensor(6, device=device))
        if text_tok.dim() == 2:
            text_tok = text_tok.unsqueeze(1)
        
        all_tokens.append(text_tok)
        all_masks.append(text_mask)

        return torch.cat(all_tokens, dim=1), torch.cat(all_masks, dim=1)
