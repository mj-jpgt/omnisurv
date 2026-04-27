"""
Prototype Ensembling
====================

Prototype-based inference for zero-shot transfer to unseen cancer types.
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Any


# Biological knowledge graph for cancer similarity
CANCER_KNOWLEDGE_GRAPH = {
    # GI Tract
    "READ": ["COAD"],
    "ESCA": ["STAD", "COAD"],
    "PAAD": ["STAD", "COAD"],
    
    # Reproductive
    "OV": ["UCEC", "BRCA"],
    "UCS": ["UCEC"],
    "CESC": ["UCEC", "HNSC"],
    
    # Kidney/Urinary
    "KIRP": ["KIRC"],
    "BLCA": ["KIRC", "LUAD"],
    "KICH": ["KIRC"],
    
    # Brain
    "LGG": ["GBM"],
    
    # Lung
    "LUSC": ["HNSC", "LUAD"],
    "LUAD": ["LUSC"],
    
    # Skin
    "SKCM": ["BRCA"],
    "UVM": ["SKCM"],
    
    # Endocrine
    "THCA": ["BRCA"],
    "ACC": ["KIRC"],
    "PCPG": ["GBM"],
    
    # Liver/Biliary
    "LIHC": ["COAD"],
    "CHOL": ["LIHC", "COAD"],
    
    # Hematologic
    "LAML": ["DLBC"],
    "DLBC": ["LAML"],
    
    # Other
    "MESO": ["SARC"],
    "THYM": ["BRCA"],
    "TGCT": ["BRCA"],
}


class PrototypeEnsembler:
    """
    Prototype-based ensembler for zero-shot cancer transfer.
    
    Uses biological knowledge to create prototype embeddings for
    unseen cancer types based on similar seen cancers.
    
    Args:
        model: Foundation model
        device: Target device
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = "cuda",
    ):
        self.model = model
        self.device = device
        self.prototypes: Dict[str, torch.Tensor] = {}
        self.seen_cancers: List[str] = []
        self.cancer_to_id: Dict[str, int] = {}
        self.knowledge_graph = CANCER_KNOWLEDGE_GRAPH
    
    def build_prototypes(
        self,
        train_embeddings: np.ndarray,
        train_cancer_ids: np.ndarray,
        id_to_cancer: Dict[int, str],
    ) -> None:
        """
        Build prototypes from training data.
        
        Args:
            train_embeddings: Training embeddings
            train_cancer_ids: Cancer type IDs
            id_to_cancer: ID to cancer name mapping
        """
        self.cancer_to_id = {v: k for k, v in id_to_cancer.items()}
        
        # Compute mean embedding per cancer type
        for cid in np.unique(train_cancer_ids):
            mask = train_cancer_ids == cid
            cancer_name = id_to_cancer[int(cid)]
            
            mean_emb = train_embeddings[mask].mean(axis=0)
            self.prototypes[cancer_name] = torch.tensor(mean_emb, device=self.device)
            self.seen_cancers.append(cancer_name)
        
        print(f"Built prototypes for {len(self.seen_cancers)} cancer types")
    
    def get_prototype_context(
        self,
        cancer_name: str,
        mix_weights: Optional[Dict[str, float]] = None,
    ) -> Optional[torch.Tensor]:
        """
        Get prototype context for a cancer type.
        
        For unseen cancers, creates a weighted mixture of similar seen cancers.
        
        Args:
            cancer_name: Cancer type name
            mix_weights: Optional custom mixing weights
        
        Returns:
            Prototype embedding or None if no similar cancers found
        """
        if cancer_name in self.prototypes:
            return self.prototypes[cancer_name]
        
        # Look up similar cancers from knowledge graph
        similar = self.knowledge_graph.get(cancer_name, [])
        available = [c for c in similar if c in self.prototypes]
        
        if not available:
            return None
        
        # Equal weighting by default
        if mix_weights is None:
            mix_weights = {c: 1.0 / len(available) for c in available}
        
        # Weighted mixture
        mixed = torch.zeros_like(self.prototypes[available[0]])
        total_weight = 0
        
        for cancer in available:
            weight = mix_weights.get(cancer, 1.0 / len(available))
            mixed += weight * self.prototypes[cancer]
            total_weight += weight
        
        return mixed / total_weight
    
    def inject_prototypes(
        self,
        unseen_cancers: List[str],
    ) -> Dict[int, torch.Tensor]:
        """
        Create prototype contexts for unseen cancers.
        
        Args:
            unseen_cancers: List of unseen cancer names
        
        Returns:
            Dictionary mapping cancer ID to prototype context
        """
        contexts = {}
        
        for cancer in unseen_cancers:
            if cancer in self.seen_cancers:
                continue
            
            proto = self.get_prototype_context(cancer)
            if proto is not None:
                cid = self.cancer_to_id.get(cancer)
                if cid is not None:
                    contexts[cid] = proto
                    print(f"  Created prototype for {cancer} from similar cancers")
        
        return contexts


class LearnedPrototypeMixer(nn.Module):
    """
    Learned prototype mixing for zero-shot transfer.
    
    Learns to combine prototypes based on query embeddings.
    
    Args:
        d_model: Embedding dimension
        n_prototypes: Maximum number of prototypes
    """
    
    def __init__(
        self,
        d_model: int = 128,
        n_prototypes: int = 33,
    ):
        super().__init__()
        self.d_model = d_model
        
        # Attention over prototypes
        self.query_proj = nn.Linear(d_model, d_model)
        self.key_proj = nn.Linear(d_model, d_model)
        self.temperature = nn.Parameter(torch.tensor(1.0))
        
    def forward(
        self,
        query: torch.Tensor,
        prototypes: torch.Tensor,
        prototype_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Mix prototypes based on query.
        
        Args:
            query: Query embedding (B, D)
            prototypes: Prototype embeddings (N, D)
            prototype_mask: Optional mask for available prototypes
        
        Returns:
            Mixed prototype (B, D)
        """
        Q = self.query_proj(query)  # (B, D)
        K = self.key_proj(prototypes)  # (N, D)
        
        # Attention scores
        scores = torch.matmul(Q, K.T) / (self.temperature + 1e-8)  # (B, N)
        
        if prototype_mask is not None:
            scores = scores.masked_fill(~prototype_mask, float("-inf"))
        
        weights = torch.softmax(scores, dim=-1)  # (B, N)
        
        # Weighted sum
        mixed = torch.matmul(weights, prototypes)  # (B, D)
        
        return mixed
