"""
OmniSurv Comprehensive Evaluation Pipeline
Mirrors eval_only_genomic.py with production-ready features:
- Fine-tuning (Phase 1B/2A/2B) for high C-index
- Attention weight extraction
- Embedding/prediction export
- Per-cancer metrics
- Model artifacts for reverse engineering
- CPU/GPU conditional logic with memory optimization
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
    # Check CUDA availability
    cuda_available = False
    try:
        cuda_available = torch.cuda.is_available() and torch.cuda.device_count() > 0
        if cuda_available:
            # Test CUDA actually works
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
        # Memory-efficient settings for CPU
        batch_size = 8  # Very small batch for CPU
        num_workers = 0
        pin_memory = False
        print(f"💻 Using CPU (memory-optimized mode)")
        print(f"   Batch size: {batch_size}, workers: {num_workers}")
    
    return device, batch_size, num_workers, pin_memory

# Import from currentimp (main implementation)
from currentimp import (
    MetaInterSurvFoundation, OmicsDataStore, FoundationDatasetFixed,
    collate_fn_fixed, make_loader_resilient, ImprovedValueEncoder,
    build_global_index, ensure_rag
)

from lifelines.utils import concordance_index

# ============================================================================
# CONFIGURATION
# ============================================================================

DEFAULT_CONFIG = {
    "d_latent": 128,
    "n_layers": 4,
    "n_heads": 4,
    "dropout": 0.1,
    "batch_size": 16,  # Reduced for memory-constrained systems
    "num_workers": 0,
    # Fine-tuning
    "run_finetuning": True,
    "phase1b_epochs": 8,
    "phase1b_lr": 1e-4,
    "phase2a_epochs": 6,
    "phase2a_lr": 1e-3,
    "phase2b_epochs": 12,
    "phase2b_lr": 5e-5,
    # Gradient accumulation (effective_batch = batch_size * grad_accum_steps)
    "grad_accum_steps": 4,
    # VICReg
    "vicreg_var_weight": 25.0,
    "vicreg_cov_weight": 1.0,
    # DISABLED: Cancer classification (shapes embeddings, not available in prod)
    "cancer_clf_weight": 0.0,  # SURVIVAL-ONLY for production robustness
    "vicreg_reg_weight": 5.0,
    # Output
    "normalize_embeddings": True,
    "save_attention_weights": True,  # Disabled to save memory
    "save_embeddings": True,
    "save_predictions": True,
    # Comprehensive evaluation
    "run_comprehensive_eval": True,
}


# ============================================================================
# LOSS FUNCTIONS (from eval_only_genomic.py)
# ============================================================================

def vicreg_loss(h, lambda_var=25.0, mu_cov=1.0, gamma=1.0):
    """VICReg loss for representation learning."""
    B, D = h.shape
    
    # Variance: encourage std >= 1
    std = torch.sqrt(h.var(dim=0) + 1e-4)
    var_loss = F.relu(1 - std).mean()
    
    # Covariance: decorrelate features
    h_centered = h - h.mean(dim=0, keepdim=True)
    cov = (h_centered.T @ h_centered) / (B - 1)
    off_diag = cov - torch.diag(torch.diag(cov))
    cov_loss = (off_diag ** 2).sum() / D
    
    return lambda_var * var_loss + mu_cov * cov_loss


def stratified_within_cancer_c_index(risks, times, events, cancers, id_to_cancer, 
                                     min_samples=10, min_events=3):
    """Compute stratified within-cancer C-index (PRIMARY METRIC)."""
    unique_cancers = np.unique(cancers)
    per_cancer = {}
    
    for cid in unique_cancers:
        mask = cancers == cid
        n_samples = mask.sum()
        n_events = events[mask].sum()
        
        if n_samples < min_samples or n_events < min_events:
            continue
        
        cancer_name = id_to_cancer.get(int(cid), f"cancer_{cid}")
        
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


# ============================================================================
# ATTENTION EXTRACTION HOOK
# ============================================================================

class AttentionExtractor:
    """Lightweight attention tracking (disabled by default to save memory)."""
    
    def __init__(self, model):
        self.model = model
        self.attention_weights = {}
        self.hooks = []
        self.enabled = False  # Disabled by default to save memory
        
    def register_hooks(self):
        """Register hooks - disabled by default."""
        pass  # Skip hook registration to avoid OOM
                    
    def clear(self):
        self.attention_weights = {}
        
    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
        
    def get_attention_summary(self):
        return {}


# ============================================================================
# DATA LOADING
# ============================================================================

def load_checkpoint_config(ckpt_dir: Path, lazy_dims=True):
    """Load config and infer dimensions from checkpoint.
    
    Args:
        ckpt_dir: Checkpoint directory
        lazy_dims: If True, use hardcoded dims to avoid loading full checkpoint (memory-efficient)
    """
    config_path = ckpt_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    
    with open(config_path) as f:
        config = json.load(f)
    
    # Load cancer types (try multiple filenames)
    cancer_to_id = {}
    for fname in ["cancer_to_id.json", "cancer_types.json"]:
        cancer_path = ckpt_dir / fname
        if cancer_path.exists():
            with open(cancer_path) as f:
                cancer_to_id = json.load(f)
            break
    
    if not cancer_to_id:
        cancer_to_id = config.get("cancer_to_id", {})
    
    # Use known checkpoint dimensions (memory-efficient - avoids loading 15MB checkpoint just for dims)
    if lazy_dims:
        ckpt_dims = {
            "rna": 1152,
            "cnv": 256, 
            "snv": 66,
            "clinical": 156
        }
        print(f"   Using known checkpoint dims (lazy mode)")
    else:
        # Infer dimensions from checkpoint weights (requires loading checkpoint)
        ckpt_dims = {}
        for ckpt_name in ["best_model.pt", "model_final.pth", "best_model_da.pt"]:
            ckpt_path = ckpt_dir / ckpt_name
            if ckpt_path.exists():
                state = torch.load(ckpt_path, map_location="cpu")
                if isinstance(state, dict) and "model" in state:
                    state = state["model"]
                
                # Extract dimensions from encoder weights
                for key, value in state.items():
                    if "rna_encoder.encoder.0.weight" in key:
                        ckpt_dims["rna"] = value.shape[1]
                    elif "cnv_encoder.encoder.0.weight" in key:
                        ckpt_dims["cnv"] = value.shape[1]
                    elif "snv_encoder.encoder.0.weight" in key:
                        ckpt_dims["snv"] = value.shape[1]
                    elif "clinical_encoder" in key and "weight" in key:
                        if value.dim() == 2:
                            ckpt_dims["clinical"] = value.shape[1]
                
                del state
                gc.collect()
                break
    
    return config, cancer_to_id, ckpt_dims


def load_data_splits(ckpt_dir: Path):
    """Load patient splits from checkpoint directory."""
    import pandas as pd
    
    # Try JSON first
    splits_path = ckpt_dir / "data_splits.json"
    if splits_path.exists():
        with open(splits_path) as f:
            splits = json.load(f)
        return splits.get("train", []), splits.get("val", []), splits.get("test", [])
    
    # Try CSV files (most common format)
    train_ids, val_ids, test_ids = [], [], []
    for name, lst in [("train_ids.csv", train_ids), ("val_ids.csv", val_ids), ("test_ids.csv", test_ids)]:
        p = ckpt_dir / name
        if p.exists():
            df = pd.read_csv(p)
            # Handle different column formats
            if 'patient_id' in df.columns:
                lst.extend(df['patient_id'].tolist())
            elif 'id' in df.columns:
                lst.extend(df['id'].tolist())
            elif df.shape[1] == 1:
                lst.extend(df.iloc[:, 0].tolist())
            else:
                lst.extend(df.iloc[:, 0].tolist())
    
    if train_ids:
        return train_ids, val_ids, test_ids
    
    # Fallback: try numpy files
    for name, lst in [("train_ids.npy", train_ids), ("val_ids.npy", val_ids), ("test_ids.npy", test_ids)]:
        p = ckpt_dir / name
        if p.exists():
            lst.extend(np.load(p, allow_pickle=True).tolist())
    
    return train_ids, val_ids, test_ids


def build_datasets(config, train_ids, val_ids, test_ids, cancer_to_id, ckpt_dims, device):
    """Build datasets with omics data."""
    biorag_root = Path(r"c:\Users\mobar\OneDrive\biorag")
    
    # Load survival data
    surv_path = biorag_root / "meta-intersurv" / "data" / "embeddings" / "patient_master" / "survival_labels.parquet"
    import pandas as pd
    surv_df = pd.read_parquet(surv_path)
    # CRITICAL: Set patient_id as index for lookup in FoundationDatasetFixed
    if 'patient_id' in surv_df.columns and not isinstance(surv_df.index, pd.Index) or surv_df.index.name != 'patient_id':
        surv_df = surv_df.set_index('patient_id')
    n_events = (surv_df['event'] > 0).sum() if 'event' in surv_df.columns else (surv_df['OS'] > 0).sum()
    print(f"✓ Loaded survival data: {len(surv_df)} patients, {n_events} events ({100*n_events/len(surv_df):.1f}%)")
    
    # Build WSI index
    wsi_root = biorag_root / "meta-intersurv" / "data" / "tcga_ut" / "embeddings_hoptimus0"
    if wsi_root.exists():
        build_global_index(str(wsi_root))
    
    # Load omics data
    config_corrected = config.copy()
    path_mappings = {
        'rna_path': 'data/embeddings/rna_geneformer/emb_out/tcga_bulk_patient.embeddings.with_pid.parquet',
        'cnv_path': 'data/embeddings/cnv_gistic/cnv_svd256.npy',
        'cnv_meta_path': 'data/embeddings/cnv_gistic/cnv_features.parquet',
        'snv_path': 'data/embeddings/patient_master/snv_reduced_features.parquet',
        'clinical_path': 'data/embeddings/patient_master/clinical_features.parquet',
    }
    
    for key, default_rel in path_mappings.items():
        if key in config_corrected:
            p = Path(config_corrected[key])
            if not p.is_absolute():
                p = biorag_root / "meta-intersurv" / config_corrected[key]
                if not p.exists():
                    p = biorag_root / "meta-intersurv" / default_rel
            config_corrected[key] = str(p)
    
    omics = OmicsDataStore(config_corrected)
    
    # Get actual dimensions
    dims = {
        'rna': max(omics.rna_dim, 100),
        'cnv': max(omics.cnv_dim, 20),
        'snv': max(omics.snv_dim, 20),
        'clinical': max(omics.clinical_dim, 28),
        'text': 768
    }
    
    print(f"\n📊 Data dimensions:")
    print(f"   RNA: {dims['rna']}, CNV: {dims['cnv']}, SNV: {dims['snv']}, Clinical: {dims['clinical']}")
    
    # Load RAG
    all_cancers = list(cancer_to_id.keys())
    bio_path, text_path = ensure_rag(config_corrected, n_rows=len(cancer_to_id), cancer_list=all_cancers)
    
    try:
        dims['text'] = np.load(text_path, mmap_mode="r").shape[1]
    except:
        pass
    
    # Build datasets
    ds_kw = dict(omics_store=omics, rna_dim=dims['rna'], cnv_dim=dims['cnv'],
                 snv_dim=dims['snv'], clinical_dim=dims['clinical'], text_dim=dims['text'])
    
    train_ds = FoundationDatasetFixed(train_ids, cancer_to_id, surv_df, **ds_kw)
    val_ds = FoundationDatasetFixed(val_ids, cancer_to_id, surv_df, **ds_kw)
    test_ds = FoundationDatasetFixed(test_ids, cancer_to_id, surv_df, **ds_kw)
    
    # Load text embeddings
    for ds in [train_ds, val_ds, test_ds]:
        ds.load_text_embeddings(text_path, all_cancers)
    
    return train_ds, val_ds, test_ds, dims, bio_path, text_path, surv_df


# ============================================================================
# MODEL BUILDING
# ============================================================================

def build_model(config, cancer_to_id, dims, ckpt_dims, device):
    """Build model and patch encoders to match checkpoint dimensions."""
    text_dim = dims.get('text', 768)
    d_latent = config["d_latent"]
    
    ctx_cfg = {
        "use_biology": True,
        "bio_dim": 128,
        "use_text": True,
        "text_dim": text_dim,
        "use_ontology": False,
        "ontology_ids": None,
    }
    
    model = MetaInterSurvFoundation(
        d_latent=d_latent,
        n_cancers=len(cancer_to_id),
        n_layers=config["n_layers"],
        n_heads=config["n_heads"],
        dropout=config["dropout"],
        context_config=ctx_cfg,
    ).to(device)
    
    print(f"✓ Built MetaInterSurvFoundation")
    
    # Patch encoders to match checkpoint dimensions AND structure
    print("\n🔧 Patching encoders to match checkpoint...")
    
    # Get checkpoint dimensions
    rna_dim = ckpt_dims.get('rna', 1152)
    cnv_dim = ckpt_dims.get('cnv', 256)
    snv_dim = ckpt_dims.get('snv', 66)
    clin_dim = 156  # Fixed from checkpoint inspection
    
    # RNA/CNV/SNV use ImprovedValueEncoder
    for mod, ckpt_dim in [('rna', rna_dim), ('cnv', cnv_dim), ('snv', snv_dim)]:
        enc = getattr(model.tokenizer, f"{mod}_encoder", None)
        if enc and hasattr(enc, "max_features"):
            current_dim = enc.max_features
            if current_dim != ckpt_dim:
                setattr(
                    model.tokenizer,
                    f"{mod}_encoder",
                    ImprovedValueEncoder(max_features=ckpt_dim, d_out=d_latent, name=mod).to(device)
                )
                print(f"   {mod}_encoder: {current_dim} → {ckpt_dim} (ImprovedValueEncoder)")
            else:
                print(f"   {mod}_encoder: {ckpt_dim} ✓")
    
    # Clinical encoder uses nn.Sequential (matching checkpoint structure)
    model.tokenizer.clinical_encoder = nn.Sequential(
        nn.Linear(clin_dim, 256),
        nn.LayerNorm(256),
        nn.GELU(),
        nn.Dropout(config["dropout"]),
        nn.Linear(256, d_latent)
    ).to(device)
    print(f"   clinical_encoder: nn.Sequential({clin_dim} → 256 → {d_latent})")
    
    # WSI and text projections
    wsi_dim = config.get("wsi_tile_dim", 1536)
    model.tokenizer.wsi_proj = nn.Linear(wsi_dim, d_latent).to(device)
    model.tokenizer.text_proj = nn.Linear(text_dim, d_latent).to(device)
    print(f"   wsi_proj: {wsi_dim} → {d_latent}")
    print(f"   text_proj: {text_dim} → {d_latent}")
    
    # CRITICAL: Patch SemanticTokenizer.forward to use correct max_features
    # The original forward() has hardcoded values (100, 20, 20, 156) that don't match
    _patch_tokenizer_forward(model.tokenizer, rna_dim, cnv_dim, snv_dim, clin_dim, d_latent)
    print(f"   ✓ Patched tokenizer forward with correct dimensions")
    
    return model


def _patch_tokenizer_forward(tokenizer, rna_dim, cnv_dim, snv_dim, clin_dim, d_latent):
    """Patch SemanticTokenizer.forward to use correct max_features dimensions."""
    import types
    
    original_forward = tokenizer.forward
    
    def patched_forward(self, batch, device):
        """Patched forward with correct max_features dimensions."""
        import torch
        
        # Get batch size
        batch_size = None
        for key in ['rna', 'cnv', 'snv', 'clinical', 'cancer_type_id']:
            if key in batch and batch[key] is not None:
                val = batch[key]
                if isinstance(val, torch.Tensor):
                    batch_size = val.shape[0]
                    break
        if batch_size is None:
            batch_size = 1
        
        all_tokens = []
        all_masks = []
        
        # 1. Cancer token
        cancer_ids = batch.get('cancer_type_id')
        if cancer_ids is not None:
            cancer_ids = cancer_ids.to(device)
            if hasattr(self, 'cancer_embed') and hasattr(self.cancer_embed, 'biology_table'):
                cancer_tok = self.cancer_embed(cancer_ids)
            else:
                cancer_tok = self.cancer_embed(cancer_ids)
            cancer_mask = torch.zeros(batch_size, 1, dtype=torch.bool, device=device)
        else:
            cancer_tok = self.unk_cancer.expand(batch_size, -1)
            cancer_mask = torch.ones(batch_size, 1, dtype=torch.bool, device=device)
        
        # Cancer token doesn't use token_norms - just add token_type_embed
        cancer_tok = cancer_tok + self.token_type_embed(torch.tensor(0, device=device))
        if cancer_tok.dim() == 2:
            cancer_tok = cancer_tok.unsqueeze(1)
        all_tokens.append(cancer_tok)
        all_masks.append(cancer_mask)
        
        # 2. WSI (use original encoding)
        wsi_data = self._get_tensor(batch, 'wsi')
        wsi_tok, wsi_missing = self._encode_wsi_any(wsi_data, batch_size, device)
        wsi_tok = self.token_norms["wsi"](wsi_tok)
        wsi_tok = wsi_tok + self.token_type_embed(torch.tensor(1, device=device))
        if wsi_tok.dim() == 2:
            wsi_tok = wsi_tok.unsqueeze(1)
        if wsi_missing.dim() == 1:
            wsi_missing = wsi_missing.unsqueeze(1)
        all_tokens.append(wsi_tok)
        all_masks.append(wsi_missing)
        
        # 3. Clinical - use PATCHED dimension
        clin_data = self._get_tensor(batch, 'clinical')
        clin_tok, clin_mask = self.encode_feature_modality(
            clin_data, batch_size, device, self.clinical_encoder,
            self.clinical_feature_id_embed, self.clinical_value_proj, clin_dim
        )
        clin_tok = self.token_norms["clinical"](clin_tok)
        clin_tok = clin_tok + self.token_type_embed(torch.tensor(2, device=device))
        all_tokens.append(clin_tok)
        all_masks.append(clin_mask)
        
        # 4. RNA - use PATCHED dimension
        rna_data = self._get_tensor(batch, 'rna')
        rna_tok, rna_mask = self.encode_feature_modality(
            rna_data, batch_size, device, self.rna_encoder,
            self.rna_feature_id_embed, self.rna_value_proj, rna_dim
        )
        rna_tok = self.token_norms["rna"](rna_tok)
        rna_tok = rna_tok + self.token_type_embed(torch.tensor(3, device=device))
        all_tokens.append(rna_tok)
        all_masks.append(rna_mask)
        
        # 5. CNV - use PATCHED dimension
        cnv_data = self._get_tensor(batch, 'cnv')
        cnv_tok, cnv_mask = self.encode_feature_modality(
            cnv_data, batch_size, device, self.cnv_encoder,
            self.cnv_feature_id_embed, self.cnv_value_proj, cnv_dim
        )
        cnv_tok = self.token_norms["cnv"](cnv_tok)
        cnv_tok = cnv_tok + self.token_type_embed(torch.tensor(4, device=device))
        all_tokens.append(cnv_tok)
        all_masks.append(cnv_mask)
        
        # 6. SNV - use PATCHED dimension
        snv_data = self._get_tensor(batch, 'snv')
        snv_tok, snv_mask = self.encode_feature_modality(
            snv_data, batch_size, device, self.snv_encoder,
            self.snv_feature_id_embed, self.snv_value_proj, snv_dim
        )
        snv_tok = self.token_norms["snv"](snv_tok)
        snv_tok = snv_tok + self.token_type_embed(torch.tensor(5, device=device))
        all_tokens.append(snv_tok)
        all_masks.append(snv_mask)
        
        # 7. Text
        text_data = self._get_tensor(batch, 'text')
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
    
    # Bind the patched forward method
    tokenizer.forward = types.MethodType(patched_forward, tokenizer)


def load_model_weights(model, ckpt_dir, device):
    """Load model weights - prefer DA/finetuned checkpoints."""
    # Prefer fine-tuned/DA checkpoints (better survival performance)
    checkpoint_files = ["best_model_da.pt", "best_model_finetuned.pt", "best_model.pt", "model_final.pth"]
    ckpt_path = None
    
    for ckpt_file in checkpoint_files:
        p = ckpt_dir / ckpt_file
        if p.exists():
            ckpt_path = p
            print(f"   Loading from {ckpt_file}...")
            break
    
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")
    
    # Load state dict
    if ckpt_path.suffix == ".pth":
        ckpt = torch.load(ckpt_path, map_location=device)
        if isinstance(ckpt, dict) and "model" in ckpt:
            state_dict = ckpt["model"]
        else:
            state_dict = ckpt
    else:
        state_dict = torch.load(ckpt_path, map_location=device)
    
    # Since we create encoders with checkpoint dimensions, we can load their weights
    # Only skip weights if we truly replaced with incompatible structure
    # RNA/CNV/SNV: ImprovedValueEncoder with matching dims - LOAD them
    # Clinical: nn.Sequential matching checkpoint - LOAD
    # wsi_proj/text_proj: simple Linear - LOAD
    skip_prefixes = [
        # Nothing to skip - all structures match checkpoint
    ]
    
    filtered_state = {}
    skipped = 0
    for key, value in state_dict.items():
        if any(key.startswith(prefix) for prefix in skip_prefixes):
            skipped += 1
            continue
        filtered_state[key] = value
    
    # Load with strict=False to handle any remaining mismatches
    missing, unexpected = model.load_state_dict(filtered_state, strict=False)
    print(f"✓ Loaded {len(filtered_state)} weights, skipped {skipped} encoder weights")
    if missing:
        print(f"   Missing: {len(missing)} keys")
    if unexpected:
        print(f"   Unexpected: {len(unexpected)} keys")
    
    return model


# ============================================================================
# SAFE TENSOR EXTRACTION (fixes batch_size=1 crash)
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


def cox_loss_batch(risk, times, events):
    """Compute Cox partial likelihood loss with batch dimension safety.
    
    Args:
        risk: (batch_size,) tensor of risk scores
        times: (batch_size,) tensor of survival times  
        events: (batch_size,) tensor of event indicators
    
    Returns:
        Scalar loss tensor with proper gradient connection
    """
    # Ensure 1D tensors
    risk = risk.view(-1)
    times = times.view(-1)
    events = events.view(-1).float()  # Ensure float for sum check
    
    batch_size = risk.shape[0]
    n_events = events.sum()
    
    # Need at least 2 samples and 1 event for Cox loss
    # Return a dummy loss that still has gradient connection via risk.mean()*0
    if batch_size < 2 or n_events < 0.5:  # Use 0.5 threshold for float safety
        return risk.mean() * 0.0  # Maintains gradient connection
    
    # Sort by time (descending)
    idx = torch.argsort(times, descending=True)
    risk_sorted = risk[idx]
    events_sorted = events[idx]
    
    # Cox partial likelihood
    log_risk = torch.logcumsumexp(risk_sorted, dim=0)
    uncensored_likelihood = (risk_sorted - log_risk) * events_sorted
    loss = -uncensored_likelihood.sum() / (n_events + 1e-8)
    
    return loss


def stratified_cox_loss_batch(risk, times, events, cancer_ids, min_samples=3, min_events=1):
    """Stratified Cox loss (per-cancer) with fallback to pan-cancer.
    
    Cancer-type AGNOSTIC - works with any/unseen cancer types.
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
# FINE-TUNING PHASES (SURVIVAL-ONLY, CHECKPOINT-RESUMABLE)
# ============================================================================

def run_finetuning(model, train_loader, val_loader, config, device, ckpt_dir, id_to_cancer):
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
        try:
            pan_c = concordance_index(times, -risks, events)
        except:
            pan_c = 0.5
        
        # Secondary: Per-cancer C-index (for diagnostics only)
        per_c = stratified_within_cancer_c_index(risks, times, events, cancers, id_to_cancer)
        
        # Representation quality
        eff_rank = compute_effective_rank(emb)
        
        return pan_c, per_c, eff_rank
    
    best_val_c = 0.0
    
    # ══════════════════════════════════════════════════════════════════════
    # Phase 1B: VICReg Representation Reshaping (with checkpoint resuming)
    # ══════════════════════════════════════════════════════════════════════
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
                    
                    # Get embeddings (safe extraction)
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
    
    # ══════════════════════════════════════════════════════════════════════
    # Phase 2A: Linear Probing (SURVIVAL-ONLY, checkpoint resumable)
    # ══════════════════════════════════════════════════════════════════════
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
                total_events = 0
                risk_std_sum = 0.0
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
                    
                    # Debug: track events and risk variance
                    total_events += events.sum().item()
                    risk_std_sum += risk.std().item()
                    
                    # Debug print first batch of first epoch
                    if step == 0 and epoch == start_epoch:
                        print(f"   [DEBUG] batch keys: {list(batch.keys())}")
                        print(f"   [DEBUG] risk: mean={risk.mean().item():.4f}, std={risk.std().item():.4f}, "
                              f"requires_grad={risk.requires_grad}")
                        raw_events = batch.get("events", batch.get("event", batch.get("status")))
                        print(f"   [DEBUG] events raw: {raw_events}, dtype={raw_events.dtype if isinstance(raw_events, torch.Tensor) else type(raw_events)}")
                        print(f"   [DEBUG] events processed: sum={events.sum().item()}, shape={events.shape}")
                    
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
                avg_risk_std = risk_std_sum / max(n_batches, 1)
                
                print(f"   Epoch {epoch+1}/{phase2a_epochs}: cox={avg_loss:.4f}, "
                      f"PAN_C={pan_c:.4f}, WITHIN_C={per_c['mean']:.4f}±{per_c['std']:.4f} "
                      f"({per_c['n_cancers']} cancers) | events={total_events:.0f}, risk_std={avg_risk_std:.4f}")
                
                # Save best (PRIMARY METRIC: within-cancer C-index)
                wc_mean = per_c['mean']
                if wc_mean > best_val_c or (wc_mean == 0.5 and pan_c > best_val_c):
                    best_val_c = max(wc_mean, pan_c) if wc_mean > 0.5 else pan_c
                    torch.save(model.state_dict(), ckpt_dir / "best_model_finetuned.pt")
                    print(f"   ✅ New best: within_c={wc_mean:.4f}, pan_c={pan_c:.4f}")
                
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
    
    # ══════════════════════════════════════════════════════════════════════
    # Phase 2B: Full Fine-Tuning (Cox + VICReg, NO cancer clf)
    # ══════════════════════════════════════════════════════════════════════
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
                    
                    # Get embeddings (safe extraction)
                    h_out = model(batch, device, mode="embed", normalize_embeddings=False)
                    h = extract_embedding_safe(h_out)
                    
                    # Get risk (safe extraction)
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
                
                # Save best (PRIMARY METRIC: within-cancer C-index)
                wc_mean = per_c['mean']
                if wc_mean > best_val_c or (wc_mean == 0.5 and pan_c > best_val_c):
                    best_val_c = max(wc_mean, pan_c) if wc_mean > 0.5 else pan_c
                    torch.save(model.state_dict(), ckpt_dir / "best_model_finetuned.pt")
                    print(f"   ✅ New best: within_c={wc_mean:.4f}, pan_c={pan_c:.4f}")
                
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
# COMPREHENSIVE ENCODING
# ============================================================================

def encode_split_comprehensive(loader, model, attention_extractor, device, split_name, config):
    """Encode split with full artifact extraction."""
    model.eval()
    
    all_emb = []
    all_risks = []
    all_times = []
    all_events = []
    all_cancers = []
    all_pids = []
    all_attention = []
    
    normalize = config.get("normalize_embeddings", True)
    save_attention = config.get("save_attention_weights", True)
    
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"   Encoding {split_name}"):
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)
            
            # Clear attention cache
            if save_attention:
                attention_extractor.clear()
            
            # Get embeddings and risks
            risk = model(batch, device, mode="survival")
            if isinstance(risk, dict):
                risk = risk.get("risk", risk.get("survival_risk"))
            # Ensure risk is 1-d array
            risk = risk.view(-1) if risk.dim() > 0 else risk.unsqueeze(0)
            
            h = model(batch, device, mode="embed", normalize_embeddings=normalize)
            if isinstance(h, dict):
                h = h.get("embedding", h.get("h"))
            
            all_emb.append(h.cpu().numpy())
            all_risks.extend(risk.cpu().numpy())
            all_times.extend(batch["times"].cpu().numpy())
            all_events.extend(batch["events"].cpu().numpy())
            all_cancers.extend(batch["cancer_type_id"].cpu().numpy())
            all_pids.extend(batch.get("patient_ids", [f"patient_{i}" for i in range(len(risk))]))
            
            # Capture attention weights
            if save_attention and attention_extractor.attention_weights:
                all_attention.append(attention_extractor.get_attention_summary())
    
    result = {
        "emb": np.concatenate(all_emb),
        "risks": np.array(all_risks),
        "times": np.array(all_times),
        "events": np.array(all_events),
        "cancers": np.array(all_cancers),
        "pids": all_pids,
    }
    
    if save_attention and all_attention:
        result["attention_summary"] = all_attention[0]  # First batch summary
    
    return result


# ============================================================================
# COMPREHENSIVE DOWNSTREAM EVALUATION
# ============================================================================

def _normalize_tcga_barcode(barcode):
    """Normalize TCGA barcode to 12-char participant ID."""
    parts = str(barcode).split("-")
    if len(parts) >= 3:
        return "-".join(parts[:3])
    return str(barcode)[:12]


def run_all_downstream_evaluations(train_data, val_data, test_data, id_to_cancer, config):
    """Run all downstream evaluations on embeddings.
    
    Evaluates: cancer classification, biomarker prediction, TMB, immune subtypes, stemness.
    All using REAL data only — no synthetic data.
    """
    import pandas as pd
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import (accuracy_score, f1_score, roc_auc_score, 
                                 average_precision_score, r2_score)
    from sklearn.preprocessing import LabelEncoder
    from scipy.stats import spearmanr
    
    results = {}
    biorag_root = Path(r"c:\Users\mobar\OneDrive\biorag")
    
    # ── 1. Cancer Classification ────────────────────────────────────────
    print("\n   🔬 1/5: Cancer Classification")
    try:
        tr_emb = train_data["emb"]
        te_emb = test_data["emb"]
        tr_labels = np.array([id_to_cancer.get(int(c), f"c{c}") for c in train_data["cancers"]])
        te_labels = np.array([id_to_cancer.get(int(c), f"c{c}") for c in test_data["cancers"]])
        
        le = LabelEncoder()
        all_labs = np.concatenate([tr_labels, te_labels])
        le.fit(all_labs)
        tr_y = le.transform(tr_labels)
        te_y = le.transform(te_labels)
        
        clf = LogisticRegression(max_iter=2000, random_state=42, C=1.0, 
                                 multi_class='multinomial', n_jobs=-1)
        clf.fit(tr_emb, tr_y)
        
        tr_pred = clf.predict(tr_emb)
        te_pred = clf.predict(te_emb)
        tr_acc = accuracy_score(tr_y, tr_pred)
        te_acc = accuracy_score(te_y, te_pred)
        tr_f1 = f1_score(tr_y, tr_pred, average='macro', zero_division=0)
        te_f1 = f1_score(te_y, te_pred, average='macro', zero_division=0)
        
        results["cancer_classification"] = {
            "train_accuracy": round(tr_acc, 4),
            "test_accuracy": round(te_acc, 4),
            "train_macro_f1": round(tr_f1, 4),
            "test_macro_f1": round(te_f1, 4),
            "n_classes": len(le.classes_),
        }
        print(f"      Train: acc={tr_acc:.4f}, F1={tr_f1:.4f}")
        print(f"      Test:  acc={te_acc:.4f}, F1={te_f1:.4f} ({len(le.classes_)} classes)")
    except Exception as e:
        print(f"      ❌ Failed: {e}")
        results["cancer_classification"] = {"error": str(e)}
    
    # ── 2. Biomarker Prediction (Mutation) ──────────────────────────────
    print("\n   🔬 2/5: Biomarker Prediction")
    try:
        snv_path = biorag_root / "meta-intersurv" / "data" / "omics" / "embeddings" / "snv_features_mc3.parquet"
        if snv_path.exists():
            snv = pd.read_parquet(snv_path)
            if 'patient_id' in snv.columns:
                snv = snv.set_index('patient_id')
            
            # Gene columns (binary mutations)
            gene_cols = [c for c in snv.columns if c.startswith('snv_gene_')]
            
            # Priority genes
            priority = ['TP53', 'KRAS', 'PIK3CA', 'PTEN', 'APC', 'BRAF', 'EGFR', 
                        'NF1', 'ARID1A', 'FBXW7', 'IDH1', 'CTNNB1', 'RB1', 'ATM', 'SETD2']
            selected_genes = []
            for g in priority:
                col = f'snv_gene_{g}'
                if col in gene_cols:
                    mutated = snv[col].sum()
                    total = len(snv[col].dropna())
                    if mutated >= 50 and (total - mutated) >= 50:
                        selected_genes.append((g, col))
            
            # Build aligned arrays
            tr_pids = [_normalize_tcga_barcode(p) for p in train_data["pids"]]
            te_pids = [_normalize_tcga_barcode(p) for p in test_data["pids"]]
            snv.index = [_normalize_tcga_barcode(str(p)) for p in snv.index]
            
            gene_results = {}
            aurocs, auprcs = [], []
            
            for gene_name, col in selected_genes[:15]:
                tr_mask = [p in snv.index for p in tr_pids]
                te_mask = [p in snv.index for p in te_pids]
                
                tr_matched_pids = [p for p, m in zip(tr_pids, tr_mask) if m]
                te_matched_pids = [p for p, m in zip(te_pids, te_mask) if m]
                
                if len(tr_matched_pids) < 50 or len(te_matched_pids) < 50:
                    continue
                
                X_tr = train_data["emb"][np.array(tr_mask)]
                X_te = test_data["emb"][np.array(te_mask)]
                y_tr = (snv.loc[tr_matched_pids, col].values > 0).astype(int)
                y_te = (snv.loc[te_matched_pids, col].values > 0).astype(int)
                
                if y_tr.sum() < 5 or y_te.sum() < 5:
                    continue
                
                gene_clf = LogisticRegression(max_iter=1000, class_weight='balanced', 
                                              random_state=42, C=0.1)
                gene_clf.fit(X_tr, y_tr)
                proba = gene_clf.predict_proba(X_te)
                y_score = proba[:, 1] if proba.shape[1] == 2 else proba.ravel()
                
                try:
                    auroc = roc_auc_score(y_te, y_score)
                    auprc = average_precision_score(y_te, y_score)
                    gene_results[gene_name] = {
                        "auroc": round(auroc, 4), "auprc": round(auprc, 4),
                        "n_pos": int(y_te.sum()), "n_neg": int((y_te == 0).sum())
                    }
                    aurocs.append(auroc)
                    auprcs.append(auprc)
                    print(f"      {gene_name}: AUROC={auroc:.4f}, AUPRC={auprc:.4f}")
                except Exception:
                    pass
            
            if aurocs:
                results["biomarker_prediction"] = {
                    "per_gene": gene_results,
                    "mean_auroc": round(np.mean(aurocs), 4),
                    "mean_auprc": round(np.mean(auprcs), 4),
                    "n_genes": len(aurocs),
                }
                print(f"      Mean AUROC={np.mean(aurocs):.4f}, Mean AUPRC={np.mean(auprcs):.4f}")
            else:
                results["biomarker_prediction"] = {"error": "no_valid_genes"}
            
            # ── 3. TMB Prediction ───────────────────────────────────────
            print("\n   🔬 3/5: TMB Prediction")
            if 'total_snvs' in snv.columns:
                tmb_col = 'total_snvs'
            elif 'nonsynonymous_snvs' in snv.columns:
                tmb_col = 'nonsynonymous_snvs'
            else:
                tmb_col = None
            
            if tmb_col:
                tmb_tr = snv.loc[[p for p in tr_pids if p in snv.index], tmb_col].values
                tmb_te = snv.loc[[p for p in te_pids if p in snv.index], tmb_col].values
                X_tr_tmb = train_data["emb"][[p in snv.index for p in tr_pids]]
                X_te_tmb = test_data["emb"][[p in snv.index for p in te_pids]]
                
                if len(tmb_tr) > 50 and len(tmb_te) > 50:
                    tmb_reg = Ridge(alpha=1.0)
                    tmb_tr_log = np.log1p(tmb_tr.astype(float))
                    tmb_te_log = np.log1p(tmb_te.astype(float))
                    tmb_reg.fit(X_tr_tmb, tmb_tr_log)
                    tmb_pred = tmb_reg.predict(X_te_tmb)
                    
                    sp_r, sp_p = spearmanr(tmb_te_log, tmb_pred)
                    r2 = r2_score(tmb_te_log, tmb_pred)
                    
                    results["tmb_prediction"] = {
                        "spearman_r": round(sp_r, 4),
                        "spearman_p": float(sp_p),
                        "r2": round(r2, 4),
                        "n_test": len(tmb_te),
                    }
                    print(f"      Spearman r={sp_r:.4f}, R²={r2:.4f}")
                else:
                    results["tmb_prediction"] = {"error": "insufficient_data"}
            else:
                results["tmb_prediction"] = {"error": "no_tmb_column"}
                print(f"      ❌ No TMB column found")
        else:
            print(f"      ❌ SNV data not found at {snv_path}")
            results["biomarker_prediction"] = {"error": "snv_data_missing"}
            results["tmb_prediction"] = {"error": "snv_data_missing"}
    except Exception as e:
        print(f"      ❌ Failed: {e}")
        results["biomarker_prediction"] = {"error": str(e)}
        results["tmb_prediction"] = {"error": str(e)}
    
    # ── 4. Immune Subtype Recovery (Thorsson) ───────────────────────────
    print("\n   🔬 4/5: Immune Subtype Recovery")
    try:
        cache_dir = Path("data_cache/eval_labels")
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        immune_labels = None
        # Try cached version
        cache_path = cache_dir / "thorsson_immune_subtypes.csv"
        if cache_path.exists():
            immune_labels = pd.read_csv(cache_path, index_col=0)
            if "immune_subtype" not in immune_labels.columns or len(immune_labels) < 100:
                immune_labels = None
        
        # Try downloading
        if immune_labels is None:
            xena_url = "https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download/Subtype_Immune_Model_Based.txt.gz"
            xena_path = cache_dir / "thorsson_immune_xena.txt.gz"
            if not xena_path.exists():
                try:
                    import urllib.request
                    print(f"      Downloading Thorsson immune subtypes...")
                    urllib.request.urlretrieve(xena_url, str(xena_path))
                except:
                    pass
            
            if xena_path.exists():
                import gzip
                df = pd.read_csv(gzip.open(str(xena_path)), sep='\t')
                if 'sample' in df.columns and 'Subtype_Immune_Model_Based' in df.columns:
                    df['patient_id'] = df['sample'].apply(_normalize_tcga_barcode)
                    df['immune_subtype'] = df['Subtype_Immune_Model_Based'].apply(
                        lambda x: next((f"C{i}" for i in range(1,7) if f"C{i}" in str(x)), None) if pd.notna(x) else None
                    )
                    immune_labels = df[['patient_id','immune_subtype']].dropna().drop_duplicates('patient_id').set_index('patient_id')
                    immune_labels.to_csv(cache_path)
                    print(f"      ✅ Loaded REAL Thorsson C1-C6: {len(immune_labels)} patients")
        
        if immune_labels is not None and len(immune_labels) > 100:
            # Match embeddings to labels
            def _match_immune(split_data):
                embs, labs = [], []
                for i, pid in enumerate(split_data["pids"]):
                    pid_n = _normalize_tcga_barcode(str(pid))
                    if pid_n in immune_labels.index:
                        lab = immune_labels.loc[pid_n, 'immune_subtype']
                        if pd.notna(lab):
                            embs.append(split_data["emb"][i])
                            labs.append(str(lab))
                return np.array(embs) if embs else np.empty((0, config["d_latent"])), np.array(labs)
            
            tr_emb_im, tr_lab_im = _match_immune(train_data)
            te_emb_im, te_lab_im = _match_immune(test_data)
            
            if len(tr_lab_im) >= 20 and len(te_lab_im) >= 20:
                le_im = LabelEncoder()
                le_im.fit(np.concatenate([tr_lab_im, te_lab_im]))
                clf_im = LogisticRegression(max_iter=2000, random_state=42, C=1.0, multi_class='multinomial')
                clf_im.fit(tr_emb_im, le_im.transform(tr_lab_im))
                te_pred_im = clf_im.predict(te_emb_im)
                
                im_acc = accuracy_score(le_im.transform(te_lab_im), te_pred_im)
                im_f1 = f1_score(le_im.transform(te_lab_im), te_pred_im, average='macro', zero_division=0)
                
                results["immune_subtype"] = {
                    "test_accuracy": round(im_acc, 4),
                    "test_macro_f1": round(im_f1, 4),
                    "n_train": len(tr_lab_im), "n_test": len(te_lab_im),
                    "classes": list(le_im.classes_),
                    "source": "thorsson_2018_real"
                }
                print(f"      Test acc={im_acc:.4f}, F1={im_f1:.4f} ({len(le_im.classes_)} subtypes)")
            else:
                results["immune_subtype"] = {"error": "insufficient_matched_samples"}
                print(f"      ⚠️ Insufficient matched samples (train={len(tr_lab_im)}, test={len(te_lab_im)})")
        else:
            results["immune_subtype"] = {"error": "labels_unavailable"}
            print(f"      ⚠️ Thorsson immune labels not available")
    except Exception as e:
        print(f"      ❌ Failed: {e}")
        results["immune_subtype"] = {"error": str(e)}
    
    # ── 5. Stemness Recovery (Malta) ────────────────────────────────────
    print("\n   🔬 5/5: Stemness Recovery")
    try:
        stemness_labels = None
        cache_path_st = cache_dir / "malta_stemness_mRNAsi.csv"
        if cache_path_st.exists():
            stemness_labels = pd.read_csv(cache_path_st, index_col=0)
            if "mRNAsi" not in stemness_labels.columns:
                stemness_labels = None
        
        if stemness_labels is None:
            xena_url_st = "https://tcga-pancan-atlas-hub.s3.us-east-1.amazonaws.com/download/StemnessScores_RNAexp_20170127.2.tsv.gz"
            xena_path_st = cache_dir / "stemness_rnass.tsv.gz"
            if not xena_path_st.exists():
                try:
                    import urllib.request
                    print(f"      Downloading Malta stemness scores...")
                    urllib.request.urlretrieve(xena_url_st, str(xena_path_st))
                except:
                    pass
            
            if xena_path_st.exists():
                import gzip
                df_st = pd.read_csv(gzip.open(str(xena_path_st)), sep='\t')
                if 'sample' in df_st.columns:
                    rnass = df_st[df_st['sample'] == 'RNAss'] if 'RNAss' in df_st['sample'].values else df_st.iloc[[0]]
                    scores = rnass.drop(columns=['sample']).T
                    scores.columns = ['mRNAsi']
                    scores['mRNAsi'] = pd.to_numeric(scores['mRNAsi'], errors='coerce')
                    scores = scores.dropna()
                    scores.index = [_normalize_tcga_barcode(s) for s in scores.index]
                    scores.index.name = 'patient_id'
                    scores = scores.groupby(scores.index).mean()
                    scores.to_csv(cache_path_st)
                    stemness_labels = scores
                    print(f"      ✅ Loaded REAL Malta stemness: {len(stemness_labels)} patients")
        
        if stemness_labels is not None and len(stemness_labels) > 100:
            def _match_stemness(split_data):
                embs, vals = [], []
                for i, pid in enumerate(split_data["pids"]):
                    pid_n = _normalize_tcga_barcode(str(pid))
                    if pid_n in stemness_labels.index:
                        v = stemness_labels.loc[pid_n, 'mRNAsi']
                        if pd.notna(v):
                            embs.append(split_data["emb"][i])
                            vals.append(float(v))
                return np.array(embs) if embs else np.empty((0, config["d_latent"])), np.array(vals)
            
            tr_emb_st, tr_val_st = _match_stemness(train_data)
            te_emb_st, te_val_st = _match_stemness(test_data)
            
            if len(tr_val_st) >= 20 and len(te_val_st) >= 20:
                st_reg = Ridge(alpha=1.0)
                st_reg.fit(tr_emb_st, tr_val_st)
                st_pred = st_reg.predict(te_emb_st)
                
                sp_r_st, sp_p_st = spearmanr(te_val_st, st_pred)
                r2_st = r2_score(te_val_st, st_pred)
                
                results["stemness"] = {
                    "spearman_r": round(sp_r_st, 4),
                    "spearman_p": float(sp_p_st),
                    "r2": round(r2_st, 4),
                    "n_train": len(tr_val_st), "n_test": len(te_val_st),
                    "source": "malta_2018_mRNAsi_real"
                }
                print(f"      Spearman r={sp_r_st:.4f}, R²={r2_st:.4f}")
            else:
                results["stemness"] = {"error": "insufficient_matched_samples"}
                print(f"      ⚠️ Insufficient matched samples")
        else:
            results["stemness"] = {"error": "labels_unavailable"}
            print(f"      ⚠️ Malta stemness labels not available")
    except Exception as e:
        print(f"      ❌ Failed: {e}")
        results["stemness"] = {"error": str(e)}
    
    return results


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description="OmniSurv Comprehensive Evaluation")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint directory")
    parser.add_argument("--device", type=str, default=None, help="Device (auto-detected if not specified)")
    parser.add_argument("--output", type=str, default="comprehensive_results.json")
    parser.add_argument("--no-finetune", action="store_true", help="Skip fine-tuning")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    args = parser.parse_args()
    
    ckpt_dir = Path(args.checkpoint)
    
    print("="*70)
    print("OmniSurv COMPREHENSIVE Evaluation")
    print("="*70)
    
    # Auto-detect device and get optimized settings
    auto_device, auto_batch, auto_workers, pin_memory = get_device_and_settings()
    device = args.device if args.device else auto_device
    
    print(f"Checkpoint: {ckpt_dir}")
    print(f"Device: {device}")
    print(f"Timestamp: {datetime.now().isoformat()}")
    print("="*70)
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 1: Load Config & Checkpoint Info
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("STEP 1: Loading Configuration")
    print(f"{'='*60}")
    
    # Use lazy_dims=True to avoid loading checkpoint just for dimensions (memory-efficient)
    config, cancer_to_id, ckpt_dims = load_checkpoint_config(ckpt_dir, lazy_dims=True)
    
    # Apply defaults only for keys not in checkpoint config
    for key, value in DEFAULT_CONFIG.items():
        if key not in config:
            config[key] = value
    
    # Override with device-specific settings
    config["batch_size"] = args.batch_size if args.batch_size else auto_batch
    config["num_workers"] = auto_workers
    config["pin_memory"] = pin_memory
    
    if args.no_finetune:
        config["run_finetuning"] = False
    
    id_to_cancer = {v: k for k, v in cancer_to_id.items()}
    print(f"✓ {len(cancer_to_id)} cancer types")
    print(f"✓ Checkpoint dims: RNA={ckpt_dims.get('rna', 'N/A')}, CNV={ckpt_dims.get('cnv', 'N/A')}, "
          f"SNV={ckpt_dims.get('snv', 'N/A')}")
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 2: Load Data Splits
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("STEP 2: Loading Data Splits")
    print(f"{'='*60}")
    
    train_ids, val_ids, test_ids = load_data_splits(ckpt_dir)
    print(f"✓ Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)}")
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 3: Build Datasets
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("STEP 3: Building Datasets")
    print(f"{'='*60}")
    
    train_ds, val_ds, test_ds, dims, bio_path, text_path, surv_df = build_datasets(
        config, train_ids, val_ids, test_ids, cancer_to_id, ckpt_dims, device
    )
    
    # Memory cleanup before creating loaders
    gc.collect()
    
    # Create loaders with device-appropriate settings
    loader_config = config.copy()
    loader_config["num_workers"] = config.get("num_workers", 0)
    
    train_loader = make_loader_resilient(train_ds, batch_size=config["batch_size"],
                                         shuffle=True, drop_last=False, 
                                         collate_fn=collate_fn_fixed, config=loader_config)
    val_loader = make_loader_resilient(val_ds, batch_size=config["batch_size"],
                                       shuffle=False, drop_last=False,
                                       collate_fn=collate_fn_fixed, config=loader_config)
    test_loader = make_loader_resilient(test_ds, batch_size=config["batch_size"],
                                        shuffle=False, drop_last=False,
                                        collate_fn=collate_fn_fixed, config=loader_config)
    
    print(f"✓ Loaders: train={len(train_loader)}, val={len(val_loader)}, test={len(test_loader)} batches")
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 4: Build & Load Model
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("STEP 4: Building Model")
    print(f"{'='*60}")
    
    # Memory cleanup before model building
    gc.collect()
    
    model = build_model(config, cancer_to_id, dims, ckpt_dims, device)
    model.load_rag_context(bio_npy_path=bio_path, text_npy_path=text_path, current_map=cancer_to_id)
    
    # Memory cleanup before loading weights
    gc.collect()
    
    model = load_model_weights(model, ckpt_dir, device)
    
    # Memory cleanup after model loaded
    gc.collect()
    
    # Setup attention extraction
    attention_extractor = AttentionExtractor(model)
    attention_extractor.register_hooks()
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 5: Fine-Tuning (Optional)
    # ══════════════════════════════════════════════════════════════════════
    cancer_clf_head = None
    if config.get("run_finetuning", True):
        print(f"\n{'='*60}")
        print("STEP 5: Fine-Tuning Pipeline")
        print(f"{'='*60}")
        
        model, best_val_c, cancer_clf_head = run_finetuning(
            model, train_loader, val_loader, config, device, ckpt_dir, id_to_cancer
        )
    else:
        print("\n⏭️ Skipping fine-tuning (--no-finetune)")
        model.eval()
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 6: Comprehensive Encoding
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("STEP 6: Comprehensive Encoding")
    print(f"{'='*60}")
    
    train_data = encode_split_comprehensive(train_loader, model, attention_extractor, device, "Train", config)
    val_data = encode_split_comprehensive(val_loader, model, attention_extractor, device, "Val", config)
    test_data = encode_split_comprehensive(test_loader, model, attention_extractor, device, "Test", config)
    
    print(f"   Train: {train_data['emb'].shape}")
    print(f"   Val: {val_data['emb'].shape}")
    print(f"   Test: {test_data['emb'].shape}")
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 7: Compute Survival Metrics
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("STEP 7: Computing Survival Metrics")
    print(f"{'='*60}")
    
    results = {
        "timestamp": datetime.now().isoformat(),
        "checkpoint": str(ckpt_dir),
        "config": {k: v for k, v in config.items() if not callable(v)},
        "data_dims": dims,
        "splits": {
            "train": len(train_ids),
            "val": len(val_ids),
            "test": len(test_ids)
        }
    }
    
    for split_name, data in [("train", train_data), ("val", val_data), ("test", test_data)]:
        try:
            c_idx = concordance_index(data["times"], -data["risks"], data["events"])
        except:
            c_idx = 0.5
        
        wc = stratified_within_cancer_c_index(
            data["risks"], data["times"], data["events"], 
            data["cancers"], id_to_cancer
        )
        
        eff_rank = compute_effective_rank(data["emb"])
        
        results[split_name] = {
            "overall_c_index": round(c_idx, 4),
            "within_cancer_c_index": wc,
            "effective_rank": round(eff_rank, 1),
            "n_patients": len(data["risks"]),
            "n_events": int(data["events"].sum())
        }
        
        print(f"\n   {split_name.upper()}:")
        print(f"      Overall C-index: {c_idx:.4f}")
        print(f"      Within-cancer C-index: {wc['mean']:.4f} ± {wc['std']:.4f}")
        print(f"      Effective rank: {eff_rank:.1f}/{config['d_latent']}")
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 8: Comprehensive Downstream Evaluation
    # ══════════════════════════════════════════════════════════════════════
    if config.get("run_comprehensive_eval", True):
        print(f"\n{'='*60}")
        print("STEP 8: Comprehensive Downstream Evaluation")
        print(f"{'='*60}")
        
        comp_results = run_all_downstream_evaluations(
            train_data, val_data, test_data, id_to_cancer, config
        )
        results["comprehensive_eval"] = comp_results
    
    # ══════════════════════════════════════════════════════════════════════
    # STEP 9: Save ALL Artifacts
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*60}")
    print("STEP 9: Saving ALL Artifacts")
    print(f"{'='*60}")
    
    output_dir = ckpt_dir / "evaluation_artifacts"
    output_dir.mkdir(exist_ok=True)
    
    import pandas as pd
    
    # Save embeddings
    if config.get("save_embeddings", True):
        np.save(output_dir / "train_embeddings.npy", train_data["emb"])
        np.save(output_dir / "val_embeddings.npy", val_data["emb"])
        np.save(output_dir / "test_embeddings.npy", test_data["emb"])
        print(f"   ✓ Embeddings saved")
    
    # Save predictions
    if config.get("save_predictions", True):
        for split_name, data in [("train", train_data), ("val", val_data), ("test", test_data)]:
            preds_df = {
                "patient_id": data["pids"],
                "risk": data["risks"].tolist(),
                "time": data["times"].tolist(),
                "event": data["events"].tolist(),
                "cancer_id": data["cancers"].tolist()
            }
            pd.DataFrame(preds_df).to_csv(output_dir / f"{split_name}_predictions.csv", index=False)
        print(f"   ✓ Predictions saved")
    
    # Save patient splits
    splits_export = {"train": train_ids, "val": val_ids, "test": test_ids}
    with open(output_dir / "patient_splits.json", "w") as f:
        json.dump(splits_export, f, indent=2)
    print(f"   ✓ Patient splits saved")
    
    # Save production model bundle
    model_bundle = {"model": model.state_dict()}
    if cancer_clf_head is not None:
        model_bundle["cancer_clf_head"] = cancer_clf_head.state_dict()
    torch.save(model_bundle, output_dir / "production_model.pt")
    print(f"   ✓ Production model bundle saved")
    
    # Save comprehensive results
    with open(output_dir / args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"   ✓ Results saved to {args.output}")
    
    with open(ckpt_dir / args.output, "w") as f:
        json.dump(results, f, indent=2, default=str)
    
    # Cleanup
    attention_extractor.remove_hooks()
    
    # ══════════════════════════════════════════════════════════════════════
    # SUMMARY
    # ══════════════════════════════════════════════════════════════════════
    print(f"\n{'='*70}")
    print("EVALUATION COMPLETE")
    print(f"{'='*70}")
    print(f"\n📊 FINAL RESULTS:")
    print(f"   Test Overall C-index:      {results['test']['overall_c_index']:.4f}")
    print(f"   Test Within-Cancer C-index: {results['test']['within_cancer_c_index']['mean']:.4f} ± {results['test']['within_cancer_c_index']['std']:.4f}")
    print(f"   Test Effective Rank:        {results['test']['effective_rank']:.1f}/{config['d_latent']}")
    
    if "comprehensive_eval" in results:
        ce = results["comprehensive_eval"]
        if "cancer_classification" in ce:
            cc = ce["cancer_classification"]
            print(f"   Cancer Clf Accuracy:       {cc.get('test_accuracy', 'N/A')}")
            print(f"   Cancer Clf Macro-F1:       {cc.get('test_macro_f1', 'N/A')}")
        if "biomarker_prediction" in ce:
            bp = ce["biomarker_prediction"]
            print(f"   Biomarker Mean AUROC:      {bp.get('mean_auroc', 'N/A')}")
            print(f"   Biomarker Mean AUPRC:      {bp.get('mean_auprc', 'N/A')}")
        if "tmb_prediction" in ce:
            tmb = ce["tmb_prediction"]
            print(f"   TMB Spearman r:            {tmb.get('spearman_r', 'N/A')}")
            print(f"   TMB R²:                    {tmb.get('r2', 'N/A')}")
        if "immune_subtype" in ce:
            im = ce["immune_subtype"]
            print(f"   Immune Subtype Acc:        {im.get('test_accuracy', 'N/A')}")
        if "stemness" in ce:
            st = ce["stemness"]
            print(f"   Stemness Spearman r:       {st.get('spearman_r', 'N/A')}")
    
    print(f"\n📁 Artifacts saved to: {output_dir}")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
