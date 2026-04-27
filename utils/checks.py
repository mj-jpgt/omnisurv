"""
Quality Checks and Diagnostics
==============================

Functions for representation quality monitoring and debugging.
"""

import numpy as np
import torch
from typing import Dict, Any, Optional, Tuple
from sklearn.neighbors import NearestNeighbors


def eff_rank(X: np.ndarray, eps: float = 1e-12) -> Tuple[float, np.ndarray]:
    """
    Compute effective rank via entropy of normalized eigenvalues.
    
    The effective rank measures how many dimensions are actually being used
    in the representation space. A low effective rank indicates collapse.
    
    Args:
        X: Embedding matrix of shape (N, D)
        eps: Small constant for numerical stability
    
    Returns:
        Tuple of (effective_rank, singular_values)
    """
    X = X - X.mean(0, keepdims=True)
    cov = (X.T @ X) / max(len(X) - 1, 1)
    s = np.linalg.svd(cov, compute_uv=False)
    p = s / (s.sum() + eps)
    H = -(p * np.log(p + eps)).sum()
    return float(np.exp(H)), s


def var_floor(x: torch.Tensor, eps: float = 1e-12) -> Tuple[float, float]:
    """
    Compute per-dimension variance floor (VICReg-style check).
    
    Args:
        x: Tensor of shape (N, D)
        eps: Small constant for numerical stability
    
    Returns:
        Tuple of (min_variance, median_variance)
    """
    v = x.var(dim=0, unbiased=False)
    return float(v.min().detach().cpu()), float(v.median().detach().cpu())


def cosine_stats(
    tag: str, 
    emb: np.ndarray, 
    n: int = 2048, 
    seed: int = 0
) -> Dict[str, float]:
    """
    Compute pairwise cosine similarity distribution statistics.
    
    High mean cosine similarity indicates embedding collapse.
    
    Args:
        tag: Label for logging
        emb: Embedding matrix of shape (N, D)
        n: Number of samples to use
        seed: Random seed
    
    Returns:
        Dictionary with mean, std, and median cosine similarity
    """
    rng = np.random.RandomState(seed)
    idx = rng.choice(len(emb), size=min(n, len(emb)), replace=False)
    X = emb[idx]
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)
    
    i = rng.randint(0, len(X), size=50000)
    j = rng.randint(0, len(X), size=50000)
    mask = i != j
    sims = (X[i[mask]] * X[j[mask]]).sum(1)
    
    qs = np.quantile(sims, [0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0])
    
    print(f"[COS {tag}] mean={sims.mean():.4f} std={sims.std():.4f}")
    print(f"  Quantiles: min={qs[0]:.4f} p01={qs[1]:.4f} p05={qs[2]:.4f} "
          f"p50={qs[3]:.4f} p95={qs[4]:.4f} p99={qs[5]:.4f} max={qs[6]:.4f}")
    
    if sims.mean() > 0.7:
        print(f"   WARNING: Mean cosine very high ({sims.mean():.3f})")
    if sims.std() < 0.1:
        print(f"   WARNING: Cosine std very low ({sims.std():.3f})")
    
    return {"mean": float(sims.mean()), "std": float(sims.std()), "median": float(qs[3])}


def alignment_uniformity_metrics(emb: np.ndarray) -> float:
    """
    Compute uniformity metric (Wang & Isola, 2020).
    
    More negative values indicate more uniform distribution on hypersphere.
    
    Args:
        emb: Embedding matrix of shape (N, D)
    
    Returns:
        Uniformity score (more negative = better)
    """
    X = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    n = len(X)
    
    idx = np.random.choice(n, size=min(2048, n), replace=False)
    pairs = np.random.choice(len(idx), size=(5000, 2), replace=True)
    dists_sq = ((X[idx[pairs[:, 0]]] - X[idx[pairs[:, 1]]]) ** 2).sum(1)
    uniformity = np.log(np.exp(-dists_sq).mean())
    
    print(f"[UNIFORMITY] {uniformity:.4f} (more negative = more uniform)")
    if uniformity > -0.5:
        print(f"   WARNING: Poor uniformity ({uniformity:.3f}), embeddings clustered")
    
    return float(uniformity)


def intrinsic_dimension_estimate(
    emb: np.ndarray, 
    n_neighbors: int = 10
) -> Optional[float]:
    """
    Estimate intrinsic dimensionality via MLE (Levina & Bickel, 2005).
    
    Args:
        emb: Embedding matrix of shape (N, D)
        n_neighbors: Number of neighbors for estimation
    
    Returns:
        Estimated intrinsic dimension, or None if estimation fails
    """
    X = emb[:min(2048, len(emb))]
    nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(X)
    distances, _ = nbrs.kneighbors(X)
    
    r = distances[:, 1:]
    dim_estimates = []
    for i in range(len(r)):
        m = r[i, -1]
        if m > 1e-10:
            dim_est = 1.0 / (np.mean(np.log(m / (r[i, :-1] + 1e-10))))
            if 0 < dim_est < 1000:
                dim_estimates.append(dim_est)
    
    if dim_estimates:
        id_est = np.median(dim_estimates)
        print(f"[INTRINSIC DIM] {id_est:.1f} (of {emb.shape[1]})")
        if id_est < 10:
            print(f"   WARNING: Very low intrinsic dimension ({id_est:.1f})")
        return float(id_est)
    return None


def print_rank_sanity(tag: str, emb: np.ndarray) -> Dict[str, float]:
    """
    Check effective rank and eigenvalue domination.
    
    Args:
        tag: Label for logging
        emb: Embedding matrix of shape (N, D)
    
    Returns:
        Dictionary with effective rank and top eigenvalue fraction
    """
    er, s = eff_rank(emb)
    frac1 = float(s[0] / (s.sum() + 1e-12))
    
    print(f"[RANK {tag}] eff_rank={er:.2f}/{emb.shape[1]}  "
          f"top_eig_frac={frac1:.3f}  eig0={s[0]:.3e} eig_last={s[-1]:.3e}")
    
    if er < 10 and emb.shape[1] >= 128:
        print(f"   WARNING: Effective rank very low ({er:.1f}) for D={emb.shape[1]}")
    if frac1 > 0.5:
        print(f"   WARNING: Top eigenvalue dominates ({frac1:.1%} of total variance)")
    if s[-1] / s[0] < 1e-6:
        print(f"   WARNING: Huge condition number (last/first eig = {s[-1]/s[0]:.2e})")
    
    return {"eff_rank": er, "top_eig_frac": frac1}


def pre_flight_representation_check(
    emb: np.ndarray, 
    name: str = "embeddings"
) -> Dict[str, Any]:
    """
    Run all pre-flight quality checks on embeddings.
    
    Args:
        emb: Embedding matrix of shape (N, D)
        name: Name for logging
    
    Returns:
        Dictionary with all quality metrics
    """
    print(f"\n{'=' * 70}")
    print(f"PRE-FLIGHT CHECK: {name}")
    print(f"{'=' * 70}")
    print(f"Shape: {emb.shape}")
    
    results = {}
    results["shape"] = list(emb.shape)
    results["rank"] = print_rank_sanity(name, emb)
    results["cosine"] = cosine_stats(name, emb)
    results["uniformity"] = alignment_uniformity_metrics(emb)
    results["intrinsic_dim"] = intrinsic_dimension_estimate(emb)
    
    return results


@torch.no_grad()
def smoke_eval(
    model: torch.nn.Module, 
    loader: torch.utils.data.DataLoader, 
    device: str, 
    n_batches: int = 5
) -> None:
    """
    Quick smoke test before full evaluation.
    
    Args:
        model: Model to test
        loader: DataLoader
        device: Device string
        n_batches: Number of batches to test
    
    Raises:
        AssertionError: If smoke test fails
    """
    model.eval()
    print(f"\n Running smoke eval ({n_batches} batches)...")
    
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                 for k, v in batch.items()}
        h = model(batch, device, mode="embed")
        assert h.shape[0] == batch["times"].shape[0], "Batch size mismatch"
        assert h.shape[1] == model.tokenizer.d_latent, "Embedding dim mismatch"
        assert not torch.isnan(h).any(), "NaN in embeddings"
    
    print("Smoke eval passed")


def check_label_leakage_permutation(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: str,
    n_batches: int = 10
) -> Dict[str, float]:
    """
    Permutation test for label leakage detection.
    
    If the model performs well on permuted labels, there may be leakage.
    
    Args:
        model: Model to test
        loader: DataLoader
        device: Device string
        n_batches: Number of batches to test
    
    Returns:
        Dictionary with original and permuted C-indices
    """
    from lifelines.utils import concordance_index
    
    model.eval()
    risks_orig, risks_perm = [], []
    times_orig, times_perm = [], []
    events_orig, events_perm = [], []
    
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                 for k, v in batch.items()}
        
        with torch.no_grad():
            risk = model(batch, device, mode="survival")
        
        risks_orig.extend(risk.cpu().numpy().tolist())
        times_orig.extend(batch["times"].cpu().numpy().tolist())
        events_orig.extend(batch["events"].cpu().numpy().tolist())
        
        # Permuted version
        perm_idx = torch.randperm(len(batch["times"]))
        risks_perm.extend(risk.cpu().numpy().tolist())
        times_perm.extend(batch["times"][perm_idx].cpu().numpy().tolist())
        events_perm.extend(batch["events"][perm_idx].cpu().numpy().tolist())
    
    c_orig = concordance_index(times_orig, -np.array(risks_orig), events_orig)
    c_perm = concordance_index(times_perm, -np.array(risks_perm), events_perm)
    
    print(f"[PERMUTATION TEST] C-index: orig={c_orig:.4f}, permuted={c_perm:.4f}")
    if c_perm > 0.55:
        print(f"   WARNING: Permuted C-index too high ({c_perm:.3f}), possible leakage!")
    else:
        print(f"   Permutation test passed (permuted ~0.5)")
    
    return {"c_orig": c_orig, "c_perm": c_perm}


@torch.no_grad()
def log_rep_health(step: int, reps: Dict[str, torch.Tensor]) -> None:
    """
    Log representation health metrics during training.
    
    Args:
        step: Current training step
        reps: Dictionary of representation tensors by modality
    """
    msg = [f"[REP step={step}]"]
    for k, v in reps.items():
        if v is not None and torch.is_tensor(v) and v.numel() > 0:
            mn, md = var_floor(v)
            msg.append(f"{k}: min_var={mn:.4f} med_var={md:.4f}")
    print(" | ".join(msg))
