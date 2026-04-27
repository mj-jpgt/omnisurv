"""
Foundation Model
================

The main OmniSurv foundation model for multimodal survival prediction.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Dict, Optional, Any, Tuple

from omnisurv.models.tokenizer import SemanticTokenizer
from omnisurv.models.components import CancerConditionedBlock


class MetaInterSurvFoundation(nn.Module):
    """
    OmniSurv: Multimodal Foundation Model for Pan-Cancer Survival Prediction.
    
    Integrates whole-slide images, genomics (RNA, CNV, SNV), clinical features,
    and biological knowledge through semantic tokenization and cross-attention
    to predict patient survival across 33 TCGA cancer types.
    
    Key features:
    - Semantic tokenization of heterogeneous modalities
    - Cancer-conditioned cross-attention
    - Per-cancer baseline hazard
    - RAG-augmented context embeddings
    - Zero-shot transfer to unseen cancer types
    
    Args:
        d_latent: Latent embedding dimension
        n_cancers: Number of cancer types
        n_layers: Number of transformer layers
        n_heads: Number of attention heads
        dropout: Dropout rate
        use_context_token2: Whether to use RAG-augmented context
        context_config: Configuration for ContextToken2
        wsi_tile_dim: WSI tile embedding dimension
    """
    
    def __init__(
        self,
        d_latent: int = 128,
        n_cancers: int = 33,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.1,
        use_context_token2: bool = True,
        context_config: Optional[Dict] = None,
        wsi_tile_dim: int = 1536,
    ):
        super().__init__()
        self.d_latent = d_latent
        self.n_cancers = n_cancers
        
        # Semantic tokenizer
        self.tokenizer = SemanticTokenizer(
            d_latent=d_latent,
            n_cancers=n_cancers,
            use_context_token2=use_context_token2,
            context_kwargs=context_config,
            wsi_tile_dim=wsi_tile_dim,
        )
        
        # Transformer blocks
        self.blocks = nn.ModuleList([
            CancerConditionedBlock(
                d_model=d_latent,
                n_heads=n_heads,
                dropout=dropout,
            )
            for _ in range(n_layers)
        ])
        
        # Per-cancer baseline hazard
        self.baseline_hazard = nn.Embedding(n_cancers, 1)
        nn.init.zeros_(self.baseline_hazard.weight)
        
        # Survival prediction head
        self.survival_head = nn.Sequential(
            nn.Linear(d_latent, d_latent // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_latent // 2, 1),
        )
        
        # Optional prompt generator (attached externally)
        self._prompt_gen = None
        self._prototype_contexts = None
        
    def forward(
        self,
        batch: Dict[str, Any],
        device: str = "cuda",
        mode: str = "survival",
        return_attn: bool = False,
        context_override: Optional[torch.Tensor] = None,
        normalize_embeddings: bool = True,
    ) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            batch: Dictionary containing patient data
            device: Target device
            mode: Output mode ('survival' or 'embed')
            return_attn: Whether to return attention weights
            context_override: Optional context embedding override
            normalize_embeddings: Whether to L2-normalize embeddings
        
        Returns:
            Risk scores (mode='survival') or embeddings (mode='embed')
        """
        # Tokenize
        tokens, mask = self.tokenizer(batch, device)
        
        # Context injection for zero-shot
        if context_override is not None:
            tokens[:, 0, :] = context_override
        
        # Transformer processing
        all_self_attn = []
        all_cross_attn = []
        
        for block in self.blocks:
            tokens, s_attn, c_attn = block(tokens, key_padding_mask=mask)
            if return_attn:
                all_self_attn.append(s_attn)
                all_cross_attn.append(c_attn)
        
        # Pool from context token
        patient_emb = tokens[:, 0, :]
        
        if mode == "embed":
            if normalize_embeddings:
                patient_emb = F.normalize(patient_emb, p=2, dim=-1)
            return patient_emb
        
        elif mode == "survival":
            B = patient_emb.shape[0]
            
            # Prompt injection if available
            if hasattr(self, "_prompt_gen") and self._prompt_gen is not None:
                c_ids = batch.get("cancer_type_id")
                if c_ids is not None:
                    c_ids = c_ids.to(device).long()
                if self.training:
                    prompt = self._prompt_gen(patient_emb, c_ids)
                else:
                    with torch.no_grad():
                        prompt = self._prompt_gen(patient_emb.detach(), c_ids)
                patient_emb = patient_emb + prompt
            
            # Prototype context for unseen cancers
            if hasattr(self, "_prototype_contexts") and self._prototype_contexts is not None:
                if "cancer_type_id" in batch:
                    c_ids = batch["cancer_type_id"].to(device).long()
                    for i in range(B):
                        cid = int(c_ids[i].item())
                        if cid in self._prototype_contexts:
                            patient_emb[i] = patient_emb[i] + self._prototype_contexts[cid].to(device)
            
            # Relative risk
            relative_risk = self.survival_head(patient_emb).squeeze(-1)
            
            # Baseline hazard
            if "cancer_type_id" in batch:
                c_ids = batch["cancer_type_id"].to(device).long()
                baseline = self.baseline_hazard(c_ids).squeeze(-1)
            else:
                baseline = torch.zeros(B, device=device)
            
            return baseline + relative_risk
        
        else:
            raise ValueError(f"Unknown mode: {mode}")
    
    def load_rag_context(
        self,
        bio_npy_path: Optional[str] = None,
        text_npy_path: Optional[str] = None,
        current_map: Optional[Dict[str, int]] = None,
    ) -> None:
        """
        Load RAG context embeddings.
        
        Args:
            bio_npy_path: Path to biology RAG embeddings
            text_npy_path: Path to text RAG embeddings
            current_map: Cancer name to ID mapping for alignment
        """
        if current_map is None:
            raise ValueError("Must provide 'current_map' (cancer_to_id) to align RAG cache.")
        
        cancer_embed = self.tokenizer.cancer_embed
        
        if bio_npy_path and os.path.exists(bio_npy_path):
            print(f"Loading Biology RAG from {bio_npy_path}...")
            if hasattr(cancer_embed, "load_biology_table_npy"):
                cancer_embed.load_biology_table_npy(bio_npy_path)
        
        if text_npy_path and os.path.exists(text_npy_path):
            print(f"Loading Text RAG from {text_npy_path}...")
            if hasattr(cancer_embed, "load_text_table_npy"):
                cancer_embed.load_text_table_npy(text_npy_path)
    
    def get_embedding(
        self,
        batch: Dict[str, Any],
        device: str = "cuda",
        normalize: bool = True,
    ) -> torch.Tensor:
        """
        Get patient embeddings.
        
        Args:
            batch: Patient data dictionary
            device: Target device
            normalize: Whether to L2-normalize
        
        Returns:
            Patient embeddings of shape (B, d_latent)
        """
        return self.forward(batch, device, mode="embed", normalize_embeddings=normalize)
    
    def predict_risk(
        self,
        batch: Dict[str, Any],
        device: str = "cuda",
    ) -> torch.Tensor:
        """
        Predict survival risk scores.
        
        Args:
            batch: Patient data dictionary
            device: Target device
        
        Returns:
            Risk scores of shape (B,)
        """
        return self.forward(batch, device, mode="survival")
    
    @torch.no_grad()
    def encode_dataset(
        self,
        loader: torch.utils.data.DataLoader,
        device: str = "cuda",
        normalize: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Encode entire dataset.
        
        Args:
            loader: DataLoader
            device: Target device
            normalize: Whether to L2-normalize embeddings
        
        Returns:
            Tuple of (embeddings, times, events, cancer_ids) as numpy arrays
        """
        self.eval()
        
        all_emb = []
        all_times = []
        all_events = []
        all_cancers = []
        
        for batch in loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            
            emb = self.get_embedding(batch, device, normalize)
            all_emb.append(emb.cpu().numpy())
            
            if "times" in batch:
                all_times.append(batch["times"].cpu().numpy())
            if "events" in batch:
                all_events.append(batch["events"].cpu().numpy())
            if "cancer_type_id" in batch:
                all_cancers.append(batch["cancer_type_id"].cpu().numpy())
        
        embeddings = np.concatenate(all_emb, axis=0)
        times = np.concatenate(all_times, axis=0) if all_times else None
        events = np.concatenate(all_events, axis=0) if all_events else None
        cancers = np.concatenate(all_cancers, axis=0) if all_cancers else None
        
        return embeddings, times, events, cancers


class SurvivalPromptGenerator(nn.Module):
    """
    Generates cancer-conditioned prompts for survival prediction.
    
    Learns to generate context vectors that improve survival prediction
    for each cancer type.
    
    Args:
        d_latent: Embedding dimension
        n_cancers: Number of cancer types
    """
    
    def __init__(self, d_latent: int = 128, n_cancers: int = 33):
        super().__init__()
        self.d_latent = d_latent
        
        # Per-cancer prompt embeddings
        self.cancer_prompts = nn.Embedding(n_cancers, d_latent)
        nn.init.normal_(self.cancer_prompts.weight, std=0.02)
        
        # Prompt refinement based on patient embedding
        self.refiner = nn.Sequential(
            nn.Linear(d_latent * 2, d_latent),
            nn.GELU(),
            nn.Linear(d_latent, d_latent),
        )
        
        # Gating
        self.gate = nn.Sequential(
            nn.Linear(d_latent * 2, 1),
            nn.Sigmoid(),
        )
        
    def forward(
        self,
        patient_emb: torch.Tensor,
        cancer_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Generate prompts.
        
        Args:
            patient_emb: Patient embeddings of shape (B, d_latent)
            cancer_ids: Cancer type IDs of shape (B,)
        
        Returns:
            Prompt vectors of shape (B, d_latent)
        """
        B = patient_emb.shape[0]
        device = patient_emb.device
        
        if cancer_ids is None:
            cancer_ids = torch.zeros(B, dtype=torch.long, device=device)
        
        # Get base prompt
        base_prompt = self.cancer_prompts(cancer_ids)
        
        # Refine based on patient
        combined = torch.cat([patient_emb, base_prompt], dim=-1)
        refined = self.refiner(combined)
        
        # Gate
        gate = self.gate(combined)
        
        return gate * refined
