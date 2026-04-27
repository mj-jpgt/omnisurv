"""
OmniSurv Comprehensive Evaluation Pipeline V2
Fixes:
1. _extract_risk preserves batch dimension (no .squeeze(-1) collapse)
2. Cancer classification DISABLED (survival-only for production robustness)
3. Checkpoint saving/resuming for each phase
4. Cancer-type agnostic evaluation (pan-cancer C-index primary)
5. Shape validation guards throughout
"""

import sys
sys.path.append(r'c:\Users\mobar\OneDrive\biorag')

import gc
import json
import argparse
from pathlib import Path
from datetime import datetime
from tqdm import tqdm
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device_and_settings():
    """Detect best device and return memory-optimized settings."""
    cuda_available = False
    try:
        cuda_available = torch.cuda.is_available() and torch.cuda.device_count() > 0
        if cuda_available:
            _ = torch.zeros(1).cuda()
    except:
        cuda_available = False
    
    if cuda_available:
        device = "cuda"
        batch_size = 64
        num_workers = 2
        pin_memory = True
        print(f"🚀 Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"   VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        device = "cpu"
        batch_size = 8
        num_workers = 0
        pin_memory = False
        print(f"💻 Using CPU (memory-optimized mode)")
        print(f"   Batch size: {batch_size}, workers: {num_workers}")
    
    return device, batch_size, num_workers, pin_memory


# Import from currentimp
from currentimp import (
    MetaInterSurvFoundation, OmicsDataStore, FoundationDatasetFixed,
    collate_fn_fixed, make_loader_resilient, ImprovedValueEncoder,
)
from lifelines.utils import concordance_index


# ============================================================================
# DEFAULT CONFIG - SURVIVAL ONLY (no cancer classification)
# ============================================================================

DEFAULT_CONFIG = {
    "d_latent": 128,
    "n_layers": 4,
    "n_heads": 4,
    "dropout": 0.1,
    "batch_size": 16,
    "num_workers": 0,
    # Fine-tuning
    "run_finetuning": True,
    "phase1b_epochs": 8,
    "phase1b_lr": 1e-4,
    "phase2a_epochs": 6,
    "phase2a_lr": 1e-3,
    "phase2b_epochs": 12,
    "phase2b_lr": 5e-5,
    # Gradient accumulation
    "grad_accum_steps": 4,
    # VICReg
    "vicreg_var_weight": 25.0,
    "vicreg_cov_weight": 1.0,
    "vicreg_reg_weight": 5.0,
    # DISABLED: Cancer classification (shapes embeddings, not available in prod)
    "cancer_clf_weight": 0.0,  # DISABLED for survival-only training
    # Output
    "normalize_embeddings": True,
    "save_attention_weights": True,
    "save_embeddings": True,
    "save_predictions": True,
    "run_comprehensive_eval": True,
}


# ============================================================================
# LOSS FUNCTIONS
# ============================================================================

def vicreg_loss(z, lambda_var=25.0, mu_cov=1.0):
    """VICReg loss for representation learning."""
    if z.shape[0] < 2:
        return torch.tensor(0.0, device=z.device, requires_grad=True)
    
    z = z - z.mean(dim=0)
    std_z = torch.sqrt(z.var(dim=0) + 1e-4)
    var_loss = F.relu(1.0 - std_z).mean()
    
    cov = (z.T @ z) / (z.shape[0] - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / z.shape[1]
    
    return lambda_var * var_loss + mu_cov * cov_loss


def cox_loss_batch(risk, times, events):
    """Compute Cox partial likelihood loss with batch dimension safety.
    
    Args:
        risk: (batch_size,) tensor of risk scores
        times: (batch_size,) tensor of survival times
        events: (batch_size,) tensor of event indicators
    
    Returns:
        Scalar loss tensor
    """
    # Ensure 1D tensors
    risk = risk.view(-1)
    times = times.view(-1)
    events = events.view(-1)
    
    batch_size = risk.shape[0]
    
    # Need at least 2 samples for Cox loss
    if batch_size < 2:
        return torch.tensor(0.0, device=risk.device, requires_grad=True)
    
    # Need at least 1 event
    if events.sum() < 1:
        return torch.tensor(0.0, device=risk.device, requires_grad=True)
    
    # Sort by time (descending)
    idx = torch.argsort(times, descending=True)
    risk_sorted = risk[idx]
    events_sorted = events[idx]
    
    # Cox partial likelihood
    log_risk = torch.logcumsumexp(risk_sorted, dim=0)
    uncensored_likelihood = (risk_sorted - log_risk) * events_sorted
    loss = -uncensored_likelihood.sum() / (events_sorted.sum() + 1e-8)
    
    return loss


def stratified_cox_loss_batch(risk, times, events, cancer_ids, min_samples=3, min_events=1):
    """Stratified Cox loss (per-cancer) with fallback to pan-cancer.
    
    This is cancer-type AGNOSTIC - it will work with any cancer types,
    including unseen ones in production.
    """
    risk = risk.view(-1)
    times = times.view(-1)
    events = events.view(-1)
    cancer_ids = cancer_ids.view(-1)
    
    total_loss = torch.tensor(0.0, device=risk.device, requires_grad=True)
    n_groups = 0
    
    # Try stratified loss
    for cid in cancer_ids.unique():
        mask = cancer_ids == cid
        n_samples = mask.sum().item()
        n_events = events[mask].sum().item()
        
        if n_samples >= min_samples and n_events >= min_events:
            group_loss = cox_loss_batch(risk[mask], times[mask], events[mask])
            if torch.isfinite(group_loss):
                total_loss = total_loss + group_loss
                n_groups += 1
    
    # Fallback to pan-cancer if no groups qualified
    if n_groups > 0:
        return total_loss / n_groups
    else:
        return cox_loss_batch(risk, times, events)


# ============================================================================
# METRICS
# ============================================================================

def compute_effective_rank(embeddings):
    """Compute effective rank of embedding matrix."""
    if embeddings.shape[0] < embeddings.shape[1]:
        return 0.0
    
    h_centered = embeddings - embeddings.mean(axis=0, keepdims=True)
    cov = (h_centered.T @ h_centered) / (h_centered.shape[0] - 1)
    eigenvals = np.linalg.eigvalsh(cov)
    eigenvals = np.maximum(eigenvals, 1e-10)
    eigenvals = eigenvals / eigenvals.sum()
    entropy = -(eigenvals * np.log(eigenvals + 1e-10)).sum()
    return float(np.exp(entropy))


def compute_pan_cancer_c_index(risks, times, events):
    """Compute pan-cancer C-index (cancer-type agnostic)."""
    try:
        return concordance_index(times, -risks, events)
    except:
        return 0.5


def compute_per_cancer_c_index(risks, times, events, cancers, id_to_cancer=None, 
                                min_samples=10, min_events=3):
    """Compute per-cancer C-index for diagnostics (not primary metric)."""
    unique_cancers = np.unique(cancers)
    per_cancer = {}
    
    for cid in unique_cancers:
        mask = cancers == cid
        n_samples = mask.sum()
        n_events = events[mask].sum()
        
        if n_samples < min_samples or n_events < min_events:
            continue
        
        cancer_name = id_to_cancer.get(int(cid), f"cancer_{cid}") if id_to_cancer else f"c{cid}"
        
        try:
            c = concordance_index(times[mask], -risks[mask], events[mask])
            per_cancer[cancer_name] = {
                "c_index": round(float(c), 4),
                "n_samples": int(n_samples),
                "n_events": int(n_events)
            }
        except:
            pass
    
    if not per_cancer:
        return {"mean": 0.5, "std": 0.0, "n_cancers": 0, "per_cancer": {}}
    
    c_values = [v["c_index"] for v in per_cancer.values()]
    return {
        "mean": round(float(np.mean(c_values)), 4),
        "std": round(float(np.std(c_values)), 4),
        "n_cancers": len(c_values),
        "per_cancer": per_cancer
    }


# ============================================================================
# SAFE TENSOR EXTRACTION
# ============================================================================

def extract_risk_safe(risk_out):
    """Extract risk tensor, ALWAYS preserving batch dimension.
    
    Never uses .squeeze(-1) which can collapse batch_size=1 to 0D.
    """
    if isinstance(risk_out, dict):
        risk = risk_out.get("risk", risk_out.get("survival_risk", risk_out.get("logits")))
    else:
        risk = risk_out
    
    if not isinstance(risk, torch.Tensor):
        raise ValueError(f"Expected tensor, got {type(risk)}")
    
    # Always flatten to 1D, preserving batch dimension
    return risk.view(-1)


def extract_embedding_safe(h_out):
    """Extract embedding tensor safely."""
    if isinstance(h_out, dict):
        h = h_out.get("embedding", h_out.get("h", h_out.get("embeddings")))
    else:
        h = h_out
    
    if not isinstance(h, torch.Tensor):
        raise ValueError(f"Expected tensor, got {type(h)}")
    
    return h


# ============================================================================
# FINE-TUNING PIPELINE (SURVIVAL-ONLY, CHECKPOINT-RESUMABLE)
# ============================================================================

def run_finetuning_v2(model, train_loader, val_loader, config, device, ckpt_dir, id_to_cancer):
    """Run Phase 1B/2A/2B fine-tuning for improved C-index.
    
    Key design decisions:
    1. SURVIVAL-ONLY: No cancer classification loss (cancer_clf_weight=0)
    2. CHECKPOINT-RESUMABLE: Each phase saves/loads checkpoints
    3. CANCER-AGNOSTIC: Works with any/unseen cancer types
    4. BATCH-SAFE: All tensor ops preserve batch dimension
    """
    d_latent = config["d_latent"]
    accum_steps = config.get("grad_accum_steps", 4)
    ckpt_dir = Path(ckpt_dir)
    
    # VICReg projection head (LayerNorm for batch_size=1 safety)
    vicreg_proj = nn.Sequential(
        nn.Linear(d_latent, d_latent * 2),
        nn.LayerNorm(d_latent * 2),
        nn.ReLU(),
        nn.Linear(d_latent * 2, d_latent)
    ).to(device)
    
    # Cancer clf head (kept for compatibility but NOT used in loss)
    n_cancers = max(len(id_to_cancer), 1)
    cancer_clf_head = nn.Linear(d_latent, n_cancers).to(device)
    
    best_val_c = 0.0
    
    # ─────────────────────────────────────────────────────────────────────
    # VALIDATION FUNCTION (cancer-type agnostic)
    # ─────────────────────────────────────────────────────────────────────
    def validate_model(model, loader, phase=""):
        """Validate model, return pan-cancer C-index (primary metric)."""
        model.eval()
        all_risks, all_times, all_events, all_cancers, all_emb = [], [], [], [], []
        
        with torch.no_grad():
            for batch in loader:
                for k, v in batch.items():
                    if isinstance(v, torch.Tensor):
                        batch[k] = v.to(device)
                
                # Get risk (safe extraction)
                risk_out = model(batch, device, mode="survival")
                risk = extract_risk_safe(risk_out)
                
                # Get embedding
                h_out = model(batch, device, mode="embed", normalize_embeddings=False)
                h = extract_embedding_safe(h_out)
                
                # Collect
                all_risks.extend(risk.cpu().numpy().tolist())
                all_times.extend(batch["times"].cpu().numpy().tolist())
                all_events.extend(batch["events"].cpu().numpy().tolist())
                all_cancers.extend(batch["cancer_type_id"].cpu().numpy().tolist())
                all_emb.append(h.cpu().numpy())
        
        risks = np.array(all_risks)
        times = np.array(all_times)
        events = np.array(all_events)
        cancers = np.array(all_cancers)
        emb = np.concatenate(all_emb, axis=0)
        
        # Primary metric: Pan-cancer C-index (cancer-type agnostic)
        pan_c = compute_pan_cancer_c_index(risks, times, events)
        
        # Secondary: Per-cancer C-index (for diagnostics only)
        per_c = compute_per_cancer_c_index(risks, times, events, cancers, id_to_cancer)
        
        # Representation quality
        eff_rank = compute_effective_rank(emb)
        
        return pan_c, per_c, eff_rank
    
    # ─────────────────────────────────────────────────────────────────────
    # PHASE 1B: VICReg Representation Reshaping
    # ─────────────────────────────────────────────────────────────────────
    phase1b_epochs = config.get("phase1b_epochs", 8)
    phase1b_ckpt = ckpt_dir / "ckpt_phase1b.pt"
    
    if phase1b_epochs > 0:
        print(f"\n{'='*60}")
        print(f"Phase 1B: VICReg Representation Reshaping ({phase1b_epochs} epochs)")
        print(f"{'='*60}")
        
        # Check for existing checkpoint
        start_epoch = 0
        if phase1b_ckpt.exists():
            print(f"   📂 Found checkpoint: {phase1b_ckpt}")
            ckpt = torch.load(phase1b_ckpt, map_location=device)
            model.load_state_dict(ckpt["model"])
            vicreg_proj.load_state_dict(ckpt["vicreg_proj"])
            start_epoch = ckpt.get("epoch", 0) + 1
            best_val_c = ckpt.get("best_val_c", 0.0)
            print(f"   ✓ Resuming from epoch {start_epoch}, best_c={best_val_c:.4f}")
        
        if start_epoch < phase1b_epochs:
            phase1b_params = list(model.parameters()) + list(vicreg_proj.parameters())
            optimizer = torch.optim.AdamW(phase1b_params, lr=config.get("phase1b_lr", 1e-4), weight_decay=1e-3)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=phase1b_epochs - start_epoch)
            
            for epoch in range(start_epoch, phase1b_epochs):
                model.train()
                vicreg_proj.train()
                ep_loss, n_batches = 0.0, 0
                optimizer.zero_grad()
                
                for step, batch in enumerate(train_loader):
                    for k, v in batch.items():
                        if isinstance(v, torch.Tensor):
                            batch[k] = v.to(device)
                    
                    # Get embeddings
                    h_out = model(batch, device, mode="embed", normalize_embeddings=False)
                    h = extract_embedding_safe(h_out)
                    
                    # Skip batch_size < 2 (VICReg needs variance)
                    if h.shape[0] < 2:
                        continue
                    
                    # VICReg loss
                    h_proj = vicreg_proj(h)
                    vic = vicreg_loss(h_proj, 
                                      lambda_var=config.get("vicreg_var_weight", 25.0),
                                      mu_cov=config.get("vicreg_cov_weight", 1.0))
                    
                    loss = vic / accum_steps
                    
                    if torch.isfinite(loss):
                        loss.backward()
                        ep_loss += vic.item()
                        n_batches += 1
                    
                    # Gradient accumulation step
                    if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                        torch.nn.utils.clip_grad_norm_(phase1b_params, 1.0)
                        optimizer.step()
                        optimizer.zero_grad()
                
                scheduler.step()
                
                # Validate
                pan_c, per_c, eff_rank = validate_model(model, val_loader, "1B")
                avg_loss = ep_loss / max(n_batches, 1)
                
                print(f"   Epoch {epoch+1}/{phase1b_epochs}: vic={avg_loss:.4f}, "
                      f"eff_rank={eff_rank:.1f}/{d_latent}, PAN_C={pan_c:.4f}")
                
                # Save checkpoint
                torch.save({
                    "model": model.state_dict(),
                    "vicreg_proj": vicreg_proj.state_dict(),
                    "epoch": epoch,
                    "best_val_c": best_val_c,
                    "pan_c": pan_c,
                    "eff_rank": eff_rank,
                }, phase1b_ckpt)
                
                # Early stopping on rank collapse
                if eff_rank < 3.0:
                    print(f"   ⚠️ Rank collapsed ({eff_rank:.1f}), stopping Phase 1B")
                    break
        else:
            print(f"   ✓ Phase 1B already completed ({start_epoch} epochs)")
    
    # ─────────────────────────────────────────────────────────────────────
    # PHASE 2A: Linear Probing (Backbone Frozen, Survival Head Only)
    # ─────────────────────────────────────────────────────────────────────
    phase2a_epochs = config.get("phase2a_epochs", 6)
    phase2a_ckpt = ckpt_dir / "ckpt_phase2a.pt"
    
    if phase2a_epochs > 0:
        print(f"\n{'='*60}")
        print(f"Phase 2A: Linear Probing ({phase2a_epochs} epochs, SURVIVAL ONLY)")
        print(f"{'='*60}")
        
        # Check for existing checkpoint
        start_epoch = 0
        if phase2a_ckpt.exists():
            print(f"   📂 Found checkpoint: {phase2a_ckpt}")
            ckpt = torch.load(phase2a_ckpt, map_location=device)
            model.load_state_dict(ckpt["model"])
            start_epoch = ckpt.get("epoch", 0) + 1
            best_val_c = ckpt.get("best_val_c", best_val_c)
            print(f"   ✓ Resuming from epoch {start_epoch}, best_c={best_val_c:.4f}")
        
        if start_epoch < phase2a_epochs:
            # Freeze backbone
            for p in model.parameters():
                p.requires_grad = False
            
            # Unfreeze survival head only
            head_unfrozen = 0
            for name, p in model.named_parameters():
                if any(k in name.lower() for k in ['survival', 'cox', 'risk', 'head', 'fc_out']):
                    p.requires_grad = True
                    head_unfrozen += 1
            
            # Fallback: unfreeze last 4 params
            if head_unfrozen == 0:
                params_list = list(model.named_parameters())
                for name, p in params_list[-4:]:
                    p.requires_grad = True
                    head_unfrozen += 1
            
            print(f"   Unfroze {head_unfrozen} survival head parameters")
            
            head_params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(head_params, lr=config.get("phase2a_lr", 1e-3), weight_decay=1e-3)
            
            for epoch in range(start_epoch, phase2a_epochs):
                model.train()
                ep_loss, n_batches = 0.0, 0
                optimizer.zero_grad()
                
                for step, batch in enumerate(train_loader):
                    for k, v in batch.items():
                        if isinstance(v, torch.Tensor):
                            batch[k] = v.to(device)
                    
                    # Get risk (safe extraction)
                    risk_out = model(batch, device, mode="survival")
                    risk = extract_risk_safe(risk_out)
                    times = batch["times"].float().view(-1)
                    events = batch["events"].float().view(-1)
                    
                    # Shape validation
                    assert risk.shape == times.shape == events.shape, \
                        f"Shape mismatch: risk={risk.shape}, times={times.shape}, events={events.shape}"
                    
                    # Cox loss (pan-cancer, cancer-type agnostic)
                    loss = cox_loss_batch(risk, times, events) / accum_steps
                    
                    if torch.isfinite(loss):
                        loss.backward()
                        ep_loss += loss.item() * accum_steps
                        n_batches += 1
                    
                    if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                        torch.nn.utils.clip_grad_norm_(head_params, 1.0)
                        optimizer.step()
                        optimizer.zero_grad()
                
                # Validate
                pan_c, per_c, eff_rank = validate_model(model, val_loader, "2A")
                avg_loss = ep_loss / max(n_batches, 1)
                
                print(f"   Epoch {epoch+1}/{phase2a_epochs}: cox={avg_loss:.4f}, "
                      f"PAN_C={pan_c:.4f}, WITHIN_C={per_c['mean']:.4f}±{per_c['std']:.4f} "
                      f"({per_c['n_cancers']} cancers)")
                
                # Save best
                if pan_c > best_val_c:
                    best_val_c = pan_c
                    torch.save(model.state_dict(), ckpt_dir / "best_model_finetuned.pt")
                    print(f"   ✅ New best: {pan_c:.4f}")
                
                # Save checkpoint
                torch.save({
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "best_val_c": best_val_c,
                    "pan_c": pan_c,
                }, phase2a_ckpt)
            
            # Unfreeze all for Phase 2B
            for p in model.parameters():
                p.requires_grad = True
        else:
            print(f"   ✓ Phase 2A already completed ({start_epoch} epochs)")
    
    # ─────────────────────────────────────────────────────────────────────
    # PHASE 2B: Full Fine-Tuning (Cox + VICReg, NO Cancer Clf)
    # ─────────────────────────────────────────────────────────────────────
    phase2b_epochs = config.get("phase2b_epochs", 12)
    phase2b_ckpt = ckpt_dir / "ckpt_phase2b.pt"
    
    if phase2b_epochs > 0:
        print(f"\n{'='*60}")
        print(f"Phase 2B: Full Fine-Tuning ({phase2b_epochs} epochs, Cox + VICReg)")
        print(f"{'='*60}")
        print(f"   ⚠️ Cancer classification DISABLED (survival-only for production)")
        
        # Check for existing checkpoint
        start_epoch = 0
        if phase2b_ckpt.exists():
            print(f"   📂 Found checkpoint: {phase2b_ckpt}")
            ckpt = torch.load(phase2b_ckpt, map_location=device)
            model.load_state_dict(ckpt["model"])
            vicreg_proj.load_state_dict(ckpt["vicreg_proj"])
            start_epoch = ckpt.get("epoch", 0) + 1
            best_val_c = ckpt.get("best_val_c", best_val_c)
            print(f"   ✓ Resuming from epoch {start_epoch}, best_c={best_val_c:.4f}")
        
        if start_epoch < phase2b_epochs:
            # All parameters (model + VICReg proj, NO cancer clf)
            all_params = list(model.parameters()) + list(vicreg_proj.parameters())
            optimizer = torch.optim.AdamW(all_params, lr=config.get("phase2b_lr", 5e-5), weight_decay=1e-3)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=phase2b_epochs - start_epoch)
            
            vic_weight = config.get("vicreg_reg_weight", 5.0)
            
            for epoch in range(start_epoch, phase2b_epochs):
                model.train()
                vicreg_proj.train()
                ep_cox, ep_vic, n_batches = 0.0, 0.0, 0
                optimizer.zero_grad()
                
                for step, batch in enumerate(train_loader):
                    for k, v in batch.items():
                        if isinstance(v, torch.Tensor):
                            batch[k] = v.to(device)
                    
                    # Get embeddings
                    h_out = model(batch, device, mode="embed", normalize_embeddings=False)
                    h = extract_embedding_safe(h_out)
                    
                    # Get risk
                    risk_out = model(batch, device, mode="survival")
                    risk = extract_risk_safe(risk_out)
                    times = batch["times"].float().view(-1)
                    events = batch["events"].float().view(-1)
                    cancer_ids = batch["cancer_type_id"].view(-1)
                    
                    # Shape validation
                    batch_size = h.shape[0]
                    assert risk.shape[0] == batch_size, f"Risk batch mismatch: {risk.shape[0]} vs {batch_size}"
                    assert times.shape[0] == batch_size, f"Times batch mismatch: {times.shape[0]} vs {batch_size}"
                    
                    # 1. Stratified Cox loss (cancer-type agnostic)
                    cox = stratified_cox_loss_batch(risk, times, events, cancer_ids)
                    
                    # 2. VICReg regularization
                    if batch_size >= 2:
                        h_proj = vicreg_proj(h)
                        vic = vicreg_loss(h_proj,
                                          lambda_var=config.get("vicreg_var_weight", 25.0),
                                          mu_cov=config.get("vicreg_cov_weight", 1.0))
                    else:
                        vic = torch.tensor(0.0, device=device)
                    
                    # Combined loss (NO cancer classification)
                    loss = (cox + vic_weight * vic) / accum_steps
                    
                    if torch.isfinite(loss):
                        loss.backward()
                        ep_cox += cox.item()
                        ep_vic += vic.item()
                        n_batches += 1
                    
                    if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
                        optimizer.step()
                        optimizer.zero_grad()
                
                scheduler.step()
                
                # Validate
                pan_c, per_c, eff_rank = validate_model(model, val_loader, "2B")
                
                print(f"   Epoch {epoch+1}/{phase2b_epochs}: cox={ep_cox/max(n_batches,1):.4f}, "
                      f"vic={ep_vic/max(n_batches,1):.4f}, "
                      f"PAN_C={pan_c:.4f}, WITHIN_C={per_c['mean']:.4f}±{per_c['std']:.4f}, "
                      f"eff_rank={eff_rank:.1f}")
                
                # Save best
                if pan_c > best_val_c:
                    best_val_c = pan_c
                    torch.save(model.state_dict(), ckpt_dir / "best_model_finetuned.pt")
                    print(f"   ✅ New best: {pan_c:.4f}")
                
                # Save checkpoint
                torch.save({
                    "model": model.state_dict(),
                    "vicreg_proj": vicreg_proj.state_dict(),
                    "epoch": epoch,
                    "best_val_c": best_val_c,
                    "pan_c": pan_c,
                    "eff_rank": eff_rank,
                }, phase2b_ckpt)
        else:
            print(f"   ✓ Phase 2B already completed ({start_epoch} epochs)")
    
    # ─────────────────────────────────────────────────────────────────────
    # RELOAD BEST MODEL
    # ─────────────────────────────────────────────────────────────────────
    best_path = ckpt_dir / "best_model_finetuned.pt"
    if best_path.exists():
        model.load_state_dict(torch.load(best_path, map_location=device))
        print(f"\n✓ Reloaded best fine-tuned model (val C={best_val_c:.4f})")
    
    model.eval()
    return model, best_val_c, cancer_clf_head


# ============================================================================
# TEST: Verify no syntax/shape errors
# ============================================================================

if __name__ == "__main__":
    print("Syntax check passed ✓")
    
    # Test tensor extraction functions
    test_risk = torch.randn(1, 1)  # Batch size 1
    extracted = extract_risk_safe(test_risk)
    assert extracted.shape == (1,), f"Expected (1,), got {extracted.shape}"
    print(f"extract_risk_safe: {test_risk.shape} -> {extracted.shape} ✓")
    
    test_risk_dict = {"risk": torch.randn(8, 1)}
    extracted = extract_risk_safe(test_risk_dict)
    assert extracted.shape == (8,), f"Expected (8,), got {extracted.shape}"
    print(f"extract_risk_safe (dict): {test_risk_dict['risk'].shape} -> {extracted.shape} ✓")
    
    # Test Cox loss
    risk = torch.randn(8)
    times = torch.rand(8)
    events = torch.randint(0, 2, (8,)).float()
    loss = cox_loss_batch(risk, times, events)
    assert loss.shape == (), f"Expected scalar, got {loss.shape}"
    print(f"cox_loss_batch: {loss.item():.4f} ✓")
    
    # Test with batch_size=1
    loss_single = cox_loss_batch(torch.randn(1), torch.rand(1), torch.ones(1))
    print(f"cox_loss_batch (batch=1): {loss_single.item():.4f} (should be 0.0) ✓")
    
    print("\nAll tests passed! ✅")
