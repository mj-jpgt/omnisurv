"""
Evaluation Tasks
================

Comprehensive evaluation tasks for survival prediction models.
"""

import numpy as np
import torch
from typing import Dict, List, Optional, Any, Tuple
from collections import defaultdict

from omnisurv.evaluation.metrics import (
    compute_c_index,
    compute_per_cancer_c_index,
    bootstrap_c_index,
)


def evaluate_survival(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str = "cuda",
    id_to_cancer: Optional[Dict[int, str]] = None,
    tier_labels: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Evaluate survival prediction performance.
    
    Args:
        model: Trained model
        loader: Data loader
        device: Target device
        id_to_cancer: Mapping from cancer ID to name
        tier_labels: Cancer tier labels for stratified analysis
    
    Returns:
        Dictionary with evaluation metrics
    """
    model.eval()
    
    all_risks = []
    all_times = []
    all_events = []
    all_cancers = []
    
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            
            risk = model(batch, device, mode="survival")
            
            all_risks.extend(risk.cpu().numpy().tolist())
            all_times.extend(batch["times"].cpu().numpy().tolist())
            all_events.extend(batch["events"].cpu().numpy().tolist())
            
            if "cancer_type_id" in batch:
                all_cancers.extend(batch["cancer_type_id"].cpu().numpy().tolist())
    
    risks = np.array(all_risks)
    times = np.array(all_times)
    events = np.array(all_events)
    cancers = np.array(all_cancers) if all_cancers else None
    
    results = {"n": len(risks), "n_events": int(events.sum())}
    
    ci_results = bootstrap_c_index(risks, times, events)
    results["c_index"] = ci_results["c_index"]
    results["c_index_ci_lower"] = ci_results["ci_lower"]
    results["c_index_ci_upper"] = ci_results["ci_upper"]
    
    if cancers is not None and id_to_cancer is not None:
        per_cancer = compute_per_cancer_c_index(risks, times, events, cancers, id_to_cancer)
        results["per_cancer"] = per_cancer
        
        if tier_labels is not None:
            tier_scores = defaultdict(list)
            for cancer, metrics in per_cancer.items():
                tier = tier_labels.get(cancer, "unknown")
                tier_scores[tier].append(metrics["c_index"])
            
            results["per_tier"] = {
                tier: {"mean_c_index": float(np.mean(scores)), "n_cancers": len(scores)}
                for tier, scores in tier_scores.items()
            }
    
    return results


def evaluate_retrieval(
    embeddings: np.ndarray,
    cancer_ids: np.ndarray,
    k_values: List[int] = None,
) -> Dict[str, float]:
    """Evaluate retrieval quality using cancer type as ground truth."""
    from sklearn.neighbors import NearestNeighbors
    
    if k_values is None:
        k_values = [5, 10, 20]
    
    n = len(embeddings)
    max_k = max(k_values) + 1
    
    nbrs = NearestNeighbors(n_neighbors=max_k, metric="cosine").fit(embeddings)
    distances, indices = nbrs.kneighbors(embeddings)
    
    results = {}
    
    for k in k_values:
        hits = 0
        for i in range(n):
            query_cancer = cancer_ids[i]
            neighbor_cancers = cancer_ids[indices[i, 1:k+1]]
            hits += (neighbor_cancers == query_cancer).sum()
        results[f"recall_at_{k}"] = float(hits / (n * k))
    
    return results


def evaluate_biomarker_prediction(
    embeddings: np.ndarray,
    labels: Dict[str, np.ndarray],
    train_mask: np.ndarray,
    test_mask: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """Evaluate biomarker prediction from embeddings."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score, balanced_accuracy_score
    
    results = {}
    X_train = embeddings[train_mask]
    X_test = embeddings[test_mask]
    
    for name, y in labels.items():
        y_train = y[train_mask]
        y_test = y[test_mask]
        
        if len(np.unique(y_train)) < 2:
            continue
        
        try:
            clf = LogisticRegression(max_iter=1000, class_weight="balanced")
            clf.fit(X_train, y_train)
            y_prob = clf.predict_proba(X_test)[:, 1]
            y_pred = clf.predict(X_test)
            
            results[name] = {
                "auroc": float(roc_auc_score(y_test, y_prob)),
                "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
            }
        except Exception as e:
            results[name] = {"error": str(e)}
    
    return results


def run_comprehensive_evaluation(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    test_loader: torch.utils.data.DataLoader,
    config: Dict[str, Any],
    id_to_cancer: Dict[int, str],
    tier_labels: Dict[str, str],
) -> Dict[str, Any]:
    """Run comprehensive evaluation suite."""
    device = config.get("device", "cuda")
    results = {}
    
    print("Running survival evaluation...")
    results["survival"] = evaluate_survival(model, test_loader, device, id_to_cancer, tier_labels)
    
    print("Running robustness evaluation...")
    results["robustness"] = evaluate_missing_modality_robustness(model, test_loader, device)
    
    return results


def evaluate_missing_modality_robustness(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str = "cuda",
) -> Dict[str, float]:
    """Evaluate robustness to missing modalities."""
    modalities = ["wsi", "clinical", "rna", "cnv", "snv", "text"]
    model.eval()
    results = {}
    
    baseline_risks, times, events = _collect_predictions(model, loader, device)
    results["baseline"] = float(compute_c_index(baseline_risks, times, events))
    
    for mod in modalities:
        risks, _, _ = _collect_predictions(model, loader, device, drop_modality=mod)
        c_index = compute_c_index(risks, times, events)
        results[f"no_{mod}"] = float(c_index)
        results[f"delta_{mod}"] = float(results["baseline"] - c_index)
    
    return results


def _collect_predictions(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str,
    drop_modality: Optional[str] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect predictions with optional modality ablation."""
    all_risks, all_times, all_events = [], [], []
    
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            
            if drop_modality is not None and drop_modality in batch:
                batch = {k: v for k, v in batch.items() if k != drop_modality}
            
            risk = model(batch, device, mode="survival")
            all_risks.extend(risk.cpu().numpy().tolist())
            all_times.extend(batch["times"].cpu().numpy().tolist())
            all_events.extend(batch["events"].cpu().numpy().tolist())
    
    return np.array(all_risks), np.array(all_times), np.array(all_events)
