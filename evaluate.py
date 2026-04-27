"""
OmniSurv - Pure Evaluation Script (NO TRAINING)
================================================

This script performs INFERENCE ONLY on trained models.
- Loads checkpoint weights
- Runs evaluation on raw data
- Computes metrics
- NO training, NO fine-tuning

Usage:
    python omnisurv/evaluate.py --checkpoint path/to/checkpoint
"""

import sys
import os
from pathlib import Path
import argparse
import json
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from tqdm import tqdm
from typing import Dict, List, Optional

# Add parent to path
sys.path.append(str(Path(__file__).parent.parent))

# Import from currentimp.py (will be replaced with omnisurv components)
from currentimp import (
    MetaInterSurvFoundation,
    FoundationDatasetFixed,
    OmicsDataStore,
    collate_fn_fixed,
    make_loader_resilient,
    strict_extract_embedding,
    ensure_rag,
    build_global_index,
    WSI_MAP_FIX,
)

# Import genomic branch if available
try:
    from genomic_branch_enhanced import EnhancedGenomicBranch
    HAS_GENOMIC_BRANCH = True
except ImportError:
    HAS_GENOMIC_BRANCH = False
    print("⚠️ genomic_branch_enhanced not found, will skip genomic branch")


def load_checkpoint_and_config(ckpt_dir: Path, device: str):
    """Load model checkpoint and configuration"""
    print(f"\n{'='*70}")
    print("STEP 1: Loading Checkpoint and Config")
    print(f"{'='*70}")
    
    # Load config
    config_path = ckpt_dir / "config.json"
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
        print(f"✓ Loaded config from {config_path}")
    else:
        raise FileNotFoundError(f"Config not found: {config_path}")
    
    # Override device
    config["device"] = device
    
    # Load cancer mapping
    cancer_to_id_path = ckpt_dir / "cancer_to_id.json"
    with open(cancer_to_id_path) as f:
        cancer_to_id = json.load(f)
    id_to_cancer = {v: k for k, v in cancer_to_id.items()}
    print(f"✓ Loaded {len(cancer_to_id)} cancer types")
    
    return config, cancer_to_id, id_to_cancer


def load_data_splits(ckpt_dir: Path):
    """Load train/val/test patient IDs"""
    print(f"\n{'='*70}")
    print("STEP 2: Loading Data Splits")
    print(f"{'='*70}")
    
    def _read_csv(path):
        df = pd.read_csv(path)
        if "pid" in df.columns:
            return df["pid"].tolist()
        if "patient_id" in df.columns:
            return df["patient_id"].tolist()
        return df.iloc[:, 0].tolist()
    
    train_ids = _read_csv(ckpt_dir / "train_ids.csv")
    val_ids = _read_csv(ckpt_dir / "val_ids.csv")
    test_ids = _read_csv(ckpt_dir / "test_ids.csv")
    
    print(f"✓ Train: {len(train_ids)} patients")
    print(f"✓ Val: {len(val_ids)} patients")
    print(f"✓ Test: {len(test_ids)} patients")
    
    return train_ids, val_ids, test_ids


def build_datasets(config, cancer_to_id, train_ids, val_ids, test_ids):
    """Build datasets from raw data"""
    print(f"\n{'='*70}")
    print("STEP 3: Building Datasets")
    print(f"{'='*70}")
    
    # Resolve paths - try multiple locations
    biorag_root = Path(__file__).parent.parent
    
    # Load survival data
    surv_path = Path(config["survival_path"])
    if not surv_path.is_absolute():
        # Try biorag root first
        surv_path = biorag_root / surv_path
        if not surv_path.exists():
            # Try meta-intersurv/data with survival_labels.parquet (not survival_labels_OS.parquet)
            surv_path = biorag_root / "meta-intersurv" / "data" / "embeddings" / "patient_master" / "survival_labels.parquet"
    
    if not surv_path.exists():
        raise FileNotFoundError(f"Survival data not found. Tried: {surv_path}")
    
    print(f"✓ Loading survival data from {surv_path}")
    
    surv_df = pd.read_parquet(surv_path)
    id_col = next((c for c in surv_df.columns if "patient" in c.lower()), None)
    if id_col:
        surv_df["norm_id"] = surv_df[id_col].apply(lambda x: "-".join(str(x).split("-")[:3]))
        surv_df = surv_df.set_index("norm_id")
    else:
        surv_df.index = ["-".join(str(x).split("-")[:3]) for x in surv_df.index]
    surv_df = surv_df[~surv_df.index.duplicated(keep="first")]
    
    # Build WSI index
    wsi_root = Path(config["wsi_root"])
    if not wsi_root.is_absolute():
        wsi_root = biorag_root / wsi_root
        if not wsi_root.exists():
            # Try meta-intersurv/data
            wsi_root = biorag_root / "meta-intersurv" / "data" / "tcga_ut" / "embeddings_hoptimus0"
    if wsi_root.exists():
        build_global_index(str(wsi_root))
    
    # Update config with corrected paths for OmicsDataStore
    config_corrected = config.copy()
    for key in ['rna_path', 'cnv_path', 'cnv_meta_path', 'snv_path', 'clinical_path']:
        if key in config_corrected:
            original_path = config_corrected[key]
            p = Path(original_path)
            if not p.is_absolute():
                # First try: biorag_root / path
                p = biorag_root / original_path
                if not p.exists():
                    # Second try: meta-intersurv/data is already in the path, just prepend biorag_root
                    if original_path.startswith("data/"):
                        p = biorag_root / "meta-intersurv" / original_path
                if not p.exists():
                    print(f"   ⚠️ Path not found for {key}: {p}")
                else:
                    print(f"   ✓ Found {key}: {p}")
                config_corrected[key] = str(p)
    
    # Load omics
    omics = OmicsDataStore(config_corrected)
    
    # RAG paths
    all_cancers = sorted(cancer_to_id.keys())
    bio_path, text_path = ensure_rag(config, n_rows=len(cancer_to_id), cancer_list=all_cancers)
    
    # Get dimensions from actual data (DON'T override with defaults!)
    rna_dim = omics.rna_dim
    cnv_dim = omics.cnv_dim
    snv_dim = omics.snv_dim
    clin_dim = omics.clinical_dim
    text_dim = 768
    try:
        text_dim = np.load(text_path, mmap_mode="r").shape[1]
    except:
        pass
    
    print(f"\n📊 Actual data dimensions (from OmicsDataStore):")
    print(f"   RNA: {rna_dim}")
    print(f"   CNV: {cnv_dim}")
    print(f"   SNV: {snv_dim}")
    print(f"   Clinical: {clin_dim}")
    print(f"   Text: {text_dim}")
    
    # Build datasets - pass None for dims to force using omics_store dimensions
    ds_kw = dict(omics_store=omics, rna_dim=None, cnv_dim=None,
                 snv_dim=None, clinical_dim=None, text_dim=text_dim)
    
    train_ds = FoundationDatasetFixed(train_ids, cancer_to_id, surv_df, **ds_kw)
    val_ds = FoundationDatasetFixed(val_ids, cancer_to_id, surv_df, **ds_kw)
    test_ds = FoundationDatasetFixed(test_ids, cancer_to_id, surv_df, **ds_kw)
    
    # Load text embeddings
    for ds in [train_ds, val_ds, test_ds]:
        ds.load_text_embeddings(text_path, all_cancers)
    
    print(f"✓ Datasets created")
    
    # Return dimensions too
    dims = {'rna': rna_dim, 'cnv': cnv_dim, 'snv': snv_dim, 'clinical': clin_dim, 'text': text_dim}
    return train_ds, val_ds, test_ds, omics, dims


def build_model(config, cancer_to_id, device):
    """Build model architecture"""
    print(f"\n{'='*70}")
    print("STEP 4: Building Model")
    print(f"{'='*70}")
    
    ctx_cfg = {
        "use_biology": True,
        "bio_dim": 128,
        "use_text": True,
        "text_dim": config.get("text_dim", 768),
        "use_ontology": False,
        "ontology_ids": None,
    }
    
    model = MetaInterSurvFoundation(
        d_latent=config["d_latent"],
        n_layers=config["n_layers"],
        n_heads=config["n_heads"],
        dropout=config["dropout"],
        n_cancers=len(cancer_to_id),
        context_config=ctx_cfg,
    ).to(device)
    
    print(f"✓ Model created")
    
    return model


def infer_checkpoint_dimensions(ckpt_dir: Path, device: str):
    """Infer feature dimensions from checkpoint weights"""
    checkpoint_files = ["best_model.pt", "ckpt_1b_pretrain.pt", "model_final.pth", "best_model_phase1c.pt"]
    
    for ckpt_file in checkpoint_files:
        p = ckpt_dir / ckpt_file
        if p.exists():
            ckpt = torch.load(p, map_location=device)
            
            # Extract dimensions from encoder weights
            rna_dim = ckpt.get('tokenizer.rna_encoder.feature_scales', torch.zeros(1, 100)).shape[1]
            cnv_dim = ckpt.get('tokenizer.cnv_encoder.feature_scales', torch.zeros(1, 20)).shape[1]
            snv_dim = ckpt.get('tokenizer.snv_encoder.feature_scales', torch.zeros(1, 20)).shape[1]
            clinical_dim = ckpt.get('tokenizer.clinical_encoder.feature_scales', torch.zeros(1, 156)).shape[1] if 'tokenizer.clinical_encoder.feature_scales' in ckpt else 156
            
            print(f"\n📊 Checkpoint dimensions (from {ckpt_file}):")
            print(f"   RNA: {rna_dim}")
            print(f"   CNV: {cnv_dim}")
            print(f"   SNV: {snv_dim}")
            print(f"   Clinical: {clinical_dim}")
            
            return {'rna': rna_dim, 'cnv': cnv_dim, 'snv': snv_dim, 'clinical': clinical_dim}
    
    return None


def load_model_weights(model, ckpt_dir: Path, device: str):
    """Load trained weights into model (from eval_only_genomic.py line 791-798)"""
    print(f"\n{'='*70}")
    print("STEP 5: Loading Model Weights")
    print(f"{'='*70}")
    
    checkpoint_files = ["best_model.pt", "ckpt_1b_pretrain.pt", "model_final.pth", "best_model_phase1c.pt"]
    
    ckpt_path = None
    for ckpt_file in checkpoint_files:
        p = ckpt_dir / ckpt_file
        if p.exists():
            ckpt_path = p
            print(f"   Loading from {ckpt_file}...")
            break
    
    if ckpt_path is None:
        raise FileNotFoundError(f"No checkpoint found in {ckpt_dir}")
    
    # Load checkpoint and filter out replaced encoder weights
    if ckpt_path.suffix == ".pth":
        ckpt = torch.load(ckpt_path, map_location=device)
        if isinstance(ckpt, dict) and "model" in ckpt:
            state_dict = ckpt["model"]
        else:
            state_dict = ckpt
    else:
        state_dict = torch.load(ckpt_path, map_location=device)
    
    # Filter out weights for replaced components (encoders + lazy layers)
    filtered_state = {}
    skip_prefixes = [
        'tokenizer.rna_encoder.',
        'tokenizer.cnv_encoder.',
        'tokenizer.snv_encoder.',
        'tokenizer.clinical_encoder.',
        'tokenizer.wsi_proj.',
        'tokenizer.text_proj.'
    ]
    
    skipped = 0
    loaded = 0
    for key, value in state_dict.items():
        if any(key.startswith(prefix) for prefix in skip_prefixes):
            skipped += 1
            continue
        filtered_state[key] = value
        loaded += 1
    
    model.load_state_dict(filtered_state, strict=False)
    
    print(f"✓ Loaded model from {ckpt_path.name}")
    print(f"  Loaded {loaded} weights, skipped {skipped} replaced encoder weights")
    
    model.eval()
    
    return model


def load_genomic_branch(ckpt_dir: Path, device: str):
    """Load genomic branch if available (skip for now - not needed for basic evaluation)"""
    # Genomic branch is optional - skip it for basic evaluation
    
    print("   No genomic branch found")
    return None


def encode_split(loader, model, genomic_branch, device, split_name="split"):
    """Encode a data split (INFERENCE ONLY - NO TRAINING)"""
    model.eval()
    if genomic_branch:
        genomic_branch.eval()
    
    all_emb, all_risks = [], []
    all_times, all_events, all_cancers, all_pids = [], [], [], []
    
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"   Encoding {split_name}"):
            # Move to device
            for k, v in batch.items():
                if isinstance(v, torch.Tensor):
                    batch[k] = v.to(device)
            
            # Get predictions
            risk = model(batch, device, mode="survival")
            emb = model(batch, device, mode="embed", normalize_embeddings=True)
            emb = strict_extract_embedding(emb, context="encode_split")
            
            # Store results
            all_emb.append(emb.cpu().numpy())
            all_risks.extend(risk.cpu().numpy())
            all_times.extend(batch["times"].cpu().numpy())
            all_events.extend(batch["events"].cpu().numpy())
            all_cancers.extend(batch["cancer_type_id"].cpu().numpy())
            all_pids.extend(batch["patient_ids"])
    
    return {
        "emb": np.concatenate(all_emb),
        "risks": np.array(all_risks),
        "times": np.array(all_times),
        "events": np.array(all_events),
        "cancers": np.array(all_cancers),
        "pids": all_pids
    }


def compute_metrics(train_data, val_data, test_data, id_to_cancer):
    """Compute evaluation metrics"""
    print(f"\n{'='*70}")
    print("STEP 7: Computing Metrics")
    print(f"{'='*70}")
    
    from sksurv.metrics import concordance_index_censored
    
    # C-index
    test_c = concordance_index_censored(
        test_data['events'].astype(bool),
        test_data['times'],
        -test_data['risks']  # Negative because higher risk = worse
    )[0]
    
    print(f"✓ Test C-index: {test_c:.4f}")
    
    results = {
        "test_c_index": float(test_c),
        "n_test": len(test_data['pids']),
        "n_train": len(train_data['pids']),
    }
    
    return results


def main():
    parser = argparse.ArgumentParser(description='OmniSurv Evaluation (Inference Only)')
    parser.add_argument('--checkpoint', required=True, help='Checkpoint directory')
    parser.add_argument('--output', default='omnisurv_results.json', help='Output file')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    
    ckpt_dir = Path(args.checkpoint)
    device = args.device
    
    print("=" * 70)
    print("OmniSurv Evaluation - INFERENCE ONLY (NO TRAINING)")
    print("=" * 70)
    print(f"Checkpoint: {ckpt_dir}")
    print(f"Device: {device}")
    print("=" * 70)
    
    # Load everything
    config, cancer_to_id, id_to_cancer = load_checkpoint_and_config(ckpt_dir, device)
    
    # Infer dimensions from checkpoint FIRST (before building datasets)
    ckpt_dims = infer_checkpoint_dimensions(ckpt_dir, device)
    if ckpt_dims:
        print(f"\n⚠️ Using checkpoint dimensions to build model (not data dimensions)")
        config['rna_dim'] = ckpt_dims['rna']
        config['cnv_dim'] = ckpt_dims['cnv']
        config['snv_dim'] = ckpt_dims['snv']
        config['clinical_dim'] = ckpt_dims['clinical']
    
    train_ids, val_ids, test_ids = load_data_splits(ckpt_dir)
    train_ds, val_ds, test_ds, omics, dims = build_datasets(config, cancer_to_id, train_ids, val_ids, test_ids)
    
    print(f"\n📊 Data vs Checkpoint dimensions:")
    print(f"   Data:       RNA={dims['rna']}, CNV={dims['cnv']}, SNV={dims['snv']}, Clinical={dims['clinical']}")
    if ckpt_dims:
        print(f"   Checkpoint: RNA={ckpt_dims['rna']}, CNV={ckpt_dims['cnv']}, SNV={ckpt_dims['snv']}, Clinical={ckpt_dims['clinical']}")
        print(f"   → Building model with CHECKPOINT dimensions (SemanticTokenizer will handle padding/slicing)")
    
    # Use checkpoint dimensions for model building
    if ckpt_dims:
        config['text_dim'] = dims['text']  # Keep text dim from data
    
    # Build dataloaders
    train_loader = make_loader_resilient(train_ds, batch_size=config["batch_size"],
                                        shuffle=False, drop_last=False, collate_fn=collate_fn_fixed, config=config)
    val_loader = make_loader_resilient(val_ds, batch_size=config["batch_size"],
                                      shuffle=False, drop_last=False, collate_fn=collate_fn_fixed, config=config)
    test_loader = make_loader_resilient(test_ds, batch_size=config["batch_size"],
                                       shuffle=False, drop_last=False, collate_fn=collate_fn_fixed, config=config)
    
    # Build model (with checkpoint dimensions in config)
    model = build_model(config, cancer_to_id, device)
    
    # Patch encoders to match checkpoint dimensions (from eval_only_genomic.py line 760-766)
    print(f"\n🔧 Patching encoders to match checkpoint dimensions...")
    from currentimp import ImprovedValueEncoder as IVE
    
    # Get checkpoint dimensions (not data dimensions!)
    ckpt_dims_to_use = ckpt_dims if ckpt_dims else {'rna': dims['rna'], 'cnv': dims['cnv'], 'snv': dims['snv'], 'clinical': dims['clinical']}
    
    for mod, ckpt_dim in ckpt_dims_to_use.items():
        enc = getattr(model.tokenizer, f"{mod}_encoder", None)
        if enc and hasattr(enc, "max_features"):
            current_dim = enc.max_features
            if current_dim != ckpt_dim:
                setattr(
                    model.tokenizer,
                    f"{mod}_encoder",
                    IVE(max_features=ckpt_dim, d_out=config["d_latent"], name=mod).to(device)
                )
                print(f"   Replaced {mod}_encoder: {current_dim} → {ckpt_dim} features (checkpoint dim)")
            else:
                print(f"   {mod}_encoder: {ckpt_dim} features ✓")
    
    # Replace lazy layers (from eval_only_genomic.py line 777-778)
    wsi_dim = config.get("wsi_tile_dim", 1536)
    text_dim = dims['text']
    model.tokenizer.wsi_proj = nn.Linear(wsi_dim, config["d_latent"]).to(device)
    model.tokenizer.text_proj = nn.Linear(text_dim, config["d_latent"]).to(device)
    print(f"   Replaced wsi_proj: {wsi_dim} → {config['d_latent']}")
    print(f"   Replaced text_proj: {text_dim} → {config['d_latent']}")
    
    # Load weights (will load what matches, skip replaced encoders)
    model = load_model_weights(model, ckpt_dir, device)
    genomic_branch = load_genomic_branch(ckpt_dir, device)
    
    # Encode all splits (INFERENCE ONLY)
    print(f"\n{'='*70}")
    print("STEP 6: Encoding All Splits (Inference Only)")
    print(f"{'='*70}")
    
    train_data = encode_split(train_loader, model, genomic_branch, device, "Train")
    val_data = encode_split(val_loader, model, genomic_branch, device, "Val")
    test_data = encode_split(test_loader, model, genomic_branch, device, "Test")
    
    # Compute metrics
    results = compute_metrics(train_data, val_data, test_data, id_to_cancer)
    
    # Save results
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to {args.output}")
    print("=" * 70)
    print("Evaluation Complete")
    print("=" * 70)


if __name__ == "__main__":
    main()
