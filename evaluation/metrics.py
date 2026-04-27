"""
Evaluation Metrics
==================

Survival analysis metrics including C-index, time-dependent AUC, and Brier score.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple, Any


def compute_c_index(
    risks: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> float:
    """
    Compute concordance index (C-index) for survival predictions.
    
    Args:
        risks: Predicted risk scores (higher = worse prognosis)
        times: Observed survival times
        events: Event indicators (1 = event, 0 = censored)
    
    Returns:
        C-index value between 0 and 1 (0.5 = random, 1.0 = perfect)
    """
    try:
        from lifelines.utils import concordance_index
        return concordance_index(times, -risks, events)
    except ImportError:
        return _compute_c_index_manual(risks, times, events)


def _compute_c_index_manual(
    risks: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
) -> float:
    """Manual C-index computation without lifelines."""
    n = len(risks)
    concordant = 0
    permissible = 0
    
    for i in range(n):
        for j in range(i + 1, n):
            if events[i] == 0 and events[j] == 0:
                continue
            
            if events[i] == 1 and times[i] < times[j]:
                permissible += 1
                if risks[i] > risks[j]:
                    concordant += 1
                elif risks[i] == risks[j]:
                    concordant += 0.5
            elif events[j] == 1 and times[j] < times[i]:
                permissible += 1
                if risks[j] > risks[i]:
                    concordant += 1
                elif risks[i] == risks[j]:
                    concordant += 0.5
            elif events[i] == 1 and events[j] == 1 and times[i] == times[j]:
                permissible += 1
                concordant += 0.5
    
    if permissible == 0:
        return 0.5
    
    return concordant / permissible


def compute_time_dependent_auc(
    risks: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    eval_times: Optional[List[float]] = None,
) -> Dict[str, float]:
    """
    Compute time-dependent AUC at specific time points.
    
    Args:
        risks: Predicted risk scores
        times: Observed survival times
        events: Event indicators
        eval_times: Time points for evaluation (default: 1, 3, 5 years)
    
    Returns:
        Dictionary with AUC at each time point
    """
    if eval_times is None:
        eval_times = [365, 365 * 3, 365 * 5]
    
    results = {}
    
    try:
        from sksurv.metrics import cumulative_dynamic_auc
        
        y_struct = np.array(
            [(bool(e), t) for e, t in zip(events, times)],
            dtype=[("event", bool), ("time", float)]
        )
        
        auc_values, mean_auc = cumulative_dynamic_auc(
            y_struct, y_struct, risks, eval_times
        )
        
        for i, t in enumerate(eval_times):
            results[f"auc_{int(t/365)}yr"] = float(auc_values[i])
        results["mean_auc"] = float(mean_auc)
        
    except ImportError:
        for t in eval_times:
            results[f"auc_{int(t/365)}yr"] = None
        results["mean_auc"] = None
        results["error"] = "sksurv not installed"
    
    return results


def compute_brier_score(
    survival_probs: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    eval_times: Optional[List[float]] = None,
) -> Dict[str, float]:
    """
    Compute Brier score for survival probability predictions.
    
    Args:
        survival_probs: Predicted survival probabilities at eval_times
        times: Observed survival times
        events: Event indicators
        eval_times: Time points for evaluation
    
    Returns:
        Dictionary with Brier score at each time point
    """
    if eval_times is None:
        eval_times = [365, 365 * 3, 365 * 5]
    
    results = {}
    
    try:
        from sksurv.metrics import brier_score
        
        y_struct = np.array(
            [(bool(e), t) for e, t in zip(events, times)],
            dtype=[("event", bool), ("time", float)]
        )
        
        times_eval, bs = brier_score(y_struct, y_struct, survival_probs, eval_times)
        
        for i, t in enumerate(eval_times):
            results[f"brier_{int(t/365)}yr"] = float(bs[i])
        results["integrated_brier"] = float(np.trapz(bs, times_eval) / (times_eval[-1] - times_eval[0]))
        
    except ImportError:
        for t in eval_times:
            results[f"brier_{int(t/365)}yr"] = None
        results["integrated_brier"] = None
        results["error"] = "sksurv not installed"
    
    return results


def compute_calibration(
    predicted_survival: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    n_bins: int = 10,
    eval_time: float = 365 * 5,
) -> Dict[str, Any]:
    """
    Compute calibration metrics for survival predictions.
    
    Args:
        predicted_survival: Predicted survival probability at eval_time
        times: Observed survival times
        events: Event indicators
        n_bins: Number of calibration bins
        eval_time: Time point for calibration
    
    Returns:
        Dictionary with calibration metrics and curve data
    """
    from lifelines import KaplanMeierFitter
    
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    
    observed = []
    predicted = []
    counts = []
    
    for i in range(n_bins):
        mask = (predicted_survival >= bin_edges[i]) & (predicted_survival < bin_edges[i + 1])
        if mask.sum() < 5:
            continue
        
        kmf = KaplanMeierFitter()
        kmf.fit(times[mask], events[mask])
        
        if eval_time <= kmf.survival_function_.index.max():
            obs_surv = kmf.survival_function_at_times(eval_time).values[0]
        else:
            obs_surv = kmf.survival_function_.iloc[-1].values[0]
        
        observed.append(obs_surv)
        predicted.append(predicted_survival[mask].mean())
        counts.append(mask.sum())
    
    observed = np.array(observed)
    predicted = np.array(predicted)
    
    if len(observed) > 1:
        calibration_slope = np.polyfit(predicted, observed, 1)[0]
        calibration_intercept = np.polyfit(predicted, observed, 1)[1]
        calibration_error = np.mean(np.abs(observed - predicted))
    else:
        calibration_slope = 1.0
        calibration_intercept = 0.0
        calibration_error = 0.0
    
    return {
        "slope": float(calibration_slope),
        "intercept": float(calibration_intercept),
        "mean_absolute_error": float(calibration_error),
        "observed": observed.tolist(),
        "predicted": predicted.tolist(),
        "counts": counts,
    }


def compute_per_cancer_c_index(
    risks: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    cancer_ids: np.ndarray,
    id_to_cancer: Dict[int, str],
    min_events: int = 5,
) -> Dict[str, Dict[str, Any]]:
    """
    Compute C-index for each cancer type separately.
    
    Args:
        risks: Predicted risk scores
        times: Observed survival times
        events: Event indicators
        cancer_ids: Cancer type IDs
        id_to_cancer: Mapping from ID to cancer name
        min_events: Minimum events required for computation
    
    Returns:
        Dictionary with per-cancer metrics
    """
    results = {}
    
    for cid in np.unique(cancer_ids):
        mask = cancer_ids == cid
        n_events = events[mask].sum()
        
        if n_events < min_events:
            continue
        
        cancer_name = id_to_cancer.get(int(cid), str(int(cid)))
        
        try:
            c_index = compute_c_index(risks[mask], times[mask], events[mask])
        except Exception:
            c_index = 0.5
        
        results[cancer_name] = {
            "c_index": float(c_index),
            "n": int(mask.sum()),
            "n_events": int(n_events),
        }
    
    return results


def bootstrap_c_index(
    risks: np.ndarray,
    times: np.ndarray,
    events: np.ndarray,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Compute C-index with bootstrap confidence intervals.
    
    Args:
        risks: Predicted risk scores
        times: Observed survival times
        events: Event indicators
        n_bootstrap: Number of bootstrap samples
        confidence: Confidence level
        seed: Random seed
    
    Returns:
        Dictionary with point estimate and confidence interval
    """
    np.random.seed(seed)
    n = len(risks)
    
    c_indices = []
    for _ in range(n_bootstrap):
        idx = np.random.choice(n, size=n, replace=True)
        try:
            c = compute_c_index(risks[idx], times[idx], events[idx])
            c_indices.append(c)
        except Exception:
            pass
    
    c_indices = np.array(c_indices)
    alpha = (1 - confidence) / 2
    
    return {
        "c_index": float(compute_c_index(risks, times, events)),
        "ci_lower": float(np.percentile(c_indices, alpha * 100)),
        "ci_upper": float(np.percentile(c_indices, (1 - alpha) * 100)),
        "std": float(c_indices.std()),
    }
