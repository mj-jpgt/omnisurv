"""
kNN Retrieval
=============

k-Nearest Neighbor retrieval for survival prediction augmentation.
"""

import numpy as np
import torch
from typing import Dict, Optional, Tuple, Any

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class HybridKNN:
    """
    Hybrid kNN retrieval for survival prediction.
    
    Blends parametric model predictions with non-parametric kNN predictions
    based on embedding similarity.
    
    Args:
        k: Number of neighbors
        temperature: Softmax temperature for neighbor weighting
        alpha_in: Blend weight for in-distribution samples (higher = more model)
        alpha_ood: Blend weight for OOD samples (higher = more model)
    """
    
    def __init__(
        self,
        k: int = 50,
        temperature: float = 0.5,
        alpha_in: float = 0.7,
        alpha_ood: float = 0.95,
    ):
        self.k = k
        self.temperature = temperature
        self.alpha_in = alpha_in
        self.alpha_ood = alpha_ood
        
        self.index = None
        self.train_risks = None
        self.train_times = None
        self.train_events = None
        self.train_cancer_ids = None
        
    def fit(
        self,
        embeddings: np.ndarray,
        risks: np.ndarray,
        times: np.ndarray,
        events: np.ndarray,
        cancer_ids: Optional[np.ndarray] = None,
    ) -> "HybridKNN":
        """
        Fit kNN index on training data.
        
        Args:
            embeddings: Training embeddings
            risks: Training risk scores
            times: Training survival times
            events: Training event indicators
            cancer_ids: Optional cancer type IDs
        
        Returns:
            Self
        """
        self.train_risks = risks.astype(np.float32)
        self.train_times = times.astype(np.float32)
        self.train_events = events.astype(np.float32)
        self.train_cancer_ids = cancer_ids
        
        # Normalize embeddings
        embeddings = embeddings.astype(np.float32)
        embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
        
        # Build FAISS index
        if FAISS_AVAILABLE:
            d = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(d)
            self.index.add(embeddings)
        else:
            self.train_embeddings = embeddings
        
        return self
    
    def predict(
        self,
        query_embeddings: np.ndarray,
        model_risks: np.ndarray,
        is_ood: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Predict risks using hybrid kNN.
        
        Args:
            query_embeddings: Query embeddings
            model_risks: Parametric model risk predictions
            is_ood: Boolean mask for OOD samples
        
        Returns:
            Blended risk predictions
        """
        query_embeddings = query_embeddings.astype(np.float32)
        query_embeddings = query_embeddings / (np.linalg.norm(query_embeddings, axis=1, keepdims=True) + 1e-8)
        
        # Get neighbors
        if FAISS_AVAILABLE:
            D, I = self.index.search(query_embeddings, self.k)
        else:
            from sklearn.neighbors import NearestNeighbors
            nbrs = NearestNeighbors(n_neighbors=self.k, metric="cosine").fit(self.train_embeddings)
            D, I = nbrs.kneighbors(query_embeddings)
            D = 1 - D  # Convert distance to similarity
        
        # Compute kNN risks
        knn_risks = self._compute_knn_risks(D, I)
        
        # Blend with model predictions
        if is_ood is None:
            is_ood = np.zeros(len(query_embeddings), dtype=bool)
        
        alpha = np.where(is_ood, self.alpha_ood, self.alpha_in)
        blended = alpha * model_risks + (1 - alpha) * knn_risks
        
        return blended
    
    def _compute_knn_risks(
        self,
        similarities: np.ndarray,
        indices: np.ndarray,
    ) -> np.ndarray:
        """Compute weighted kNN risk predictions."""
        # Softmax weights
        weights = np.exp(similarities / self.temperature)
        weights = weights / (weights.sum(axis=1, keepdims=True) + 1e-8)
        
        # Weighted average of neighbor risks
        neighbor_risks = self.train_risks[indices]
        knn_risks = (weights * neighbor_risks).sum(axis=1)
        
        return knn_risks


class KNNSurvivalPredictor:
    """
    Pure kNN survival predictor.
    
    Predicts survival based on similar patients in the training set.
    
    Args:
        k: Number of neighbors
        temperature: Softmax temperature
    """
    
    def __init__(self, k: int = 50, temperature: float = 0.5):
        self.k = k
        self.temperature = temperature
        self.index = None
        self.train_data = None
    
    def fit(
        self,
        embeddings: np.ndarray,
        times: np.ndarray,
        events: np.ndarray,
    ) -> "KNNSurvivalPredictor":
        """Fit on training data."""
        embeddings = embeddings.astype(np.float32)
        embeddings = embeddings / (np.linalg.norm(embeddings, axis=1, keepdims=True) + 1e-8)
        
        self.train_data = {
            "times": times.astype(np.float32),
            "events": events.astype(np.float32),
        }
        
        if FAISS_AVAILABLE:
            d = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(d)
            self.index.add(embeddings)
        else:
            self.train_embeddings = embeddings
        
        return self
    
    def predict_risk(self, query_embeddings: np.ndarray) -> np.ndarray:
        """Predict risk scores based on neighbor survival."""
        query_embeddings = query_embeddings.astype(np.float32)
        query_embeddings = query_embeddings / (np.linalg.norm(query_embeddings, axis=1, keepdims=True) + 1e-8)
        
        if FAISS_AVAILABLE:
            D, I = self.index.search(query_embeddings, self.k)
        else:
            from sklearn.neighbors import NearestNeighbors
            nbrs = NearestNeighbors(n_neighbors=self.k, metric="cosine").fit(self.train_embeddings)
            D, I = nbrs.kneighbors(query_embeddings)
            D = 1 - D
        
        # Weighted average of neighbor times (inverted as risk)
        weights = np.exp(D / self.temperature)
        weights = weights / (weights.sum(axis=1, keepdims=True) + 1e-8)
        
        neighbor_times = self.train_data["times"][I]
        weighted_times = (weights * neighbor_times).sum(axis=1)
        
        # Risk = negative time (shorter time = higher risk)
        return -weighted_times
