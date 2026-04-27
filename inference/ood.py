"""
OOD Detection
=============

Out-of-distribution detection for robust inference.
"""

import numpy as np
from typing import Dict, Optional, Tuple

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


def compute_ood_scores(
    train_embeddings: np.ndarray,
    query_embeddings: np.ndarray,
    k: int = 10,
) -> np.ndarray:
    """
    Compute OOD scores based on distance to training distribution.
    
    Args:
        train_embeddings: Training set embeddings
        query_embeddings: Query embeddings
        k: Number of neighbors for distance computation
    
    Returns:
        OOD scores (higher = more OOD)
    """
    train_embeddings = train_embeddings.astype(np.float32)
    query_embeddings = query_embeddings.astype(np.float32)
    
    # Normalize
    train_embeddings = train_embeddings / (np.linalg.norm(train_embeddings, axis=1, keepdims=True) + 1e-8)
    query_embeddings = query_embeddings / (np.linalg.norm(query_embeddings, axis=1, keepdims=True) + 1e-8)
    
    if FAISS_AVAILABLE:
        d = train_embeddings.shape[1]
        index = faiss.IndexFlatIP(d)
        index.add(train_embeddings)
        D, _ = index.search(query_embeddings, k)
        # Mean similarity to k nearest neighbors
        mean_sim = D.mean(axis=1)
    else:
        from sklearn.neighbors import NearestNeighbors
        nbrs = NearestNeighbors(n_neighbors=k, metric="cosine").fit(train_embeddings)
        distances, _ = nbrs.kneighbors(query_embeddings)
        mean_sim = 1 - distances.mean(axis=1)
    
    # OOD score = 1 - similarity (higher = more OOD)
    return 1 - mean_sim


class OODRouter:
    """
    OOD-aware routing for inference.
    
    Routes predictions differently based on whether samples are
    in-distribution or out-of-distribution.
    
    Args:
        threshold_percentile: Percentile of training distances for threshold
        k: Number of neighbors for OOD scoring
    """
    
    def __init__(
        self,
        threshold_percentile: float = 5.0,
        k: int = 10,
    ):
        self.threshold_percentile = threshold_percentile
        self.k = k
        self.threshold = None
        self.train_embeddings = None
    
    def fit(self, train_embeddings: np.ndarray) -> "OODRouter":
        """
        Fit OOD threshold on training data.
        
        Args:
            train_embeddings: Training embeddings
        
        Returns:
            Self
        """
        train_embeddings = train_embeddings.astype(np.float32)
        train_embeddings = train_embeddings / (np.linalg.norm(train_embeddings, axis=1, keepdims=True) + 1e-8)
        self.train_embeddings = train_embeddings
        
        # Compute leave-one-out OOD scores
        ood_scores = compute_ood_scores(train_embeddings, train_embeddings, self.k + 1)
        
        # Set threshold at percentile
        self.threshold = np.percentile(ood_scores, self.threshold_percentile)
        
        return self
    
    def is_ood(self, query_embeddings: np.ndarray) -> np.ndarray:
        """
        Determine if samples are OOD.
        
        Args:
            query_embeddings: Query embeddings
        
        Returns:
            Boolean mask (True = OOD)
        """
        if self.train_embeddings is None:
            raise ValueError("Must call fit() first")
        
        ood_scores = compute_ood_scores(self.train_embeddings, query_embeddings, self.k)
        return ood_scores > self.threshold
    
    def get_ood_scores(self, query_embeddings: np.ndarray) -> np.ndarray:
        """Get raw OOD scores."""
        if self.train_embeddings is None:
            raise ValueError("Must call fit() first")
        
        return compute_ood_scores(self.train_embeddings, query_embeddings, self.k)
