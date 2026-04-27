"""
OmniSurv Inference Module
=========================

Inference utilities including kNN retrieval, OOD detection, and prototypes.
"""

from omnisurv.inference.knn import HybridKNN, KNNSurvivalPredictor
from omnisurv.inference.ood import OODRouter, compute_ood_scores
from omnisurv.inference.prototype import PrototypeEnsembler

__all__ = [
    "HybridKNN",
    "KNNSurvivalPredictor",
    "OODRouter",
    "compute_ood_scores",
    "PrototypeEnsembler",
]
