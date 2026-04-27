"""
OmniSurv Configuration
======================

Default configuration and utilities for managing hyperparameters.
"""

import torch
from pathlib import Path
from typing import Dict, Any, Optional
import json


def get_default_config() -> Dict[str, Any]:
    """
    Get the default OmniSurv configuration.
    
    Returns:
        Dict containing all configuration parameters with sensible defaults.
    """
    return {
        # =================================================================
        # Data Paths
        # =================================================================
        "survival_path": "data/embeddings/patient_master/survival_labels_OS.parquet",
        "wsi_root": "data/tcga_ut/embeddings_hoptimus0",
        "rna_path": "data/embeddings/rna_geneformer/emb_out/tcga_bulk_patient.embeddings.with_pid.parquet",
        "cnv_path": "data/embeddings/cnv_gistic/cnv_svd256.npy",
        "cnv_meta_path": "data/embeddings/cnv_gistic/cnv_features.parquet",
        "snv_path": "data/embeddings/patient_master/snv_reduced_features.parquet",
        "clinical_path": "data/embeddings/patient_master/clinical_features.parquet",
        "rag_cache_dir": "data_cache/biology_rag",
        "output_dir": "training_runs",
        
        # =================================================================
        # Model Architecture
        # =================================================================
        "d_latent": 128,           # Latent embedding dimension
        "n_layers": 2,             # Number of transformer layers
        "n_heads": 4,              # Number of attention heads
        "dropout": 0.1,            # Dropout rate
        "wsi_tile_dim": 1536,      # WSI tile embedding dimension (H-optimus-0)
        "n_time_bins": 10,         # Discrete time bins for survival
        
        # =================================================================
        # Reproducibility
        # =================================================================
        "seed": 42,
        
        # =================================================================
        # Data Loading
        # =================================================================
        "batch_size": 128,
        "num_workers": 0,
        "pin_memory": True,
        
        # =================================================================
        # Phase 1A: EMA Distillation
        # =================================================================
        "ema_lr": 1e-3,
        "ema_epochs": 10,
        
        # =================================================================
        # Phase 1B: Self-Supervised Pretraining
        # =================================================================
        "pretrain_lr": 5e-4,
        "pretrain_epochs": 15,
        "n_cancer_families": 7,
        "use_pcgrad": False,
        "adv_epsilon": 0.01,
        
        # VICReg Loss Weights
        "vicreg_sim_weight": 25.0,
        "vicreg_var_weight": 25.0,
        "vicreg_cov_weight": 1.0,
        "vicreg_proj_dim": 512,
        
        # Backbone Regularization
        "decorr_weight": 1.0,
        "var_eq_weight": 10.0,
        "ortho_weight": 1.0,
        "gain_reg_weight": 0.01,
        "max_log_gain": 3.0,
        "var_ema_momentum": 0.97,
        "task_loss_warmup_epochs": 2,
        "spectral_weight": 1.0,
        "spectral_floor": 0.01,
        "mod_var_weight": 2.0,
        "mod_var_floor": 0.1,
        "ctx_var_floor": 0.5,
        
        # EBR (Explicit Basis Reallocation)
        "ebr_weight": 1.5,
        "ebr_force_active": True,
        "ebr_patience": 3,
        "ebr_threshold": 0.1,
        "ebr_hidden_mult": 2,
        
        # Embedding Normalization
        "normalize_embeddings": True,
        
        # Modality Dropout
        "p_drop_wsi": 0.2,
        "p_drop_clin": 0.1,
        "p_drop_omics": 0.15,
        "p_drop_text": 0.05,
        "drop_warmup_epochs": 5,
        
        # =================================================================
        # Phase 2: Survival Fine-tuning (LP-FT)
        # =================================================================
        "surv_lr": 5e-5,
        "surv_epochs": 50,
        "patience": 10,
        "lp_epochs": 5,                 # Linear probe epochs before fine-tuning
        "ft_backbone_lr_mult": 0.1,     # Backbone LR multiplier during FT
        "surv_weight_decay": 1e-3,
        "surv_emb_dropout": 0.1,
        "stratified_cox": True,
        "strat_min_group": 5,
        "strat_pan_weight": 0.3,
        "grad_clip": 1.0,
        "use_amp": True,
        
        # =================================================================
        # Phase 6: kNN Retrieval
        # =================================================================
        "knn_k": 50,
        "knn_temp": 0.1,
        "knn_temperature": 0.5,
        "knn_alpha_in": 0.7,
        "knn_alpha_ood": 0.95,
        "knn_cancer_aware": True,
        
        # =================================================================
        # Phase 7: Test-Time Training
        # =================================================================
        "use_ttt": False,
        "ttt_steps": 20,
        "ttt_lr": 5e-5,
        "ttt_lora_rank": 8,
        "ttt_ema_decay": 0.999,
        "ttt_entropy_threshold": 0.5,
        "ttt_var_floor": 0.001,
        "ttt_p_wsi": 0.15,
        "ttt_p_clin": 0.05,
        "ttt_p_omics": 0.1,
        "ttt_p_text": 0.1,
        
        # =================================================================
        # Quality Monitoring
        # =================================================================
        "run_preflight_checks": True,
        "run_smoke_eval": True,
        "run_permutation_test": False,
        "run_linear_probe": False,
        "log_rep_health_every": 100,
        "min_std_threshold": 0.3,
        "min_eff_rank_threshold": 50,
        
        # =================================================================
        # Evaluation
        # =================================================================
        "run_ablations": True,
        "run_few_shot": True,
        "run_comprehensive_eval": True,
        "run_biomarker_eval": True,
        "run_imputation_eval": True,
        "run_calibration_eval": True,
        "run_robustness_eval": True,
        "run_tme_eval": True,
        "run_subtype_eval": True,
        "run_interpretability_eval": True,
        "run_therapy_eval": False,
        
        # =================================================================
        # Genomic Recovery (Phase 1C)
        # =================================================================
        "run_genomic_recovery": True,
        "genomic_recovery_epochs": 30,
        "genomic_recovery_lr": 1e-3,
        "genomic_recovery_wd": 1e-3,
        "genomic_recovery_patience": 10,
        "genomic_recon_weight": 1.0,
        "genomic_contrastive_weight": 0.5,
        "genomic_contrastive_temp": 0.1,
        "genomic_var_weight": 2.0,
        "genomic_var_floor": 0.1,
        "genomic_branch_cox_weight": 1.0,
        "genomic_branch_hidden": 256,
        "ensemble_learned_alpha": True,
        "ensemble_mode": "learned",
        "ensemble_branch_cox_weight": 0.5,
        
        # =================================================================
        # Device
        # =================================================================
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }


# Default configuration instance
CONFIG = get_default_config()


def load_config(path: str) -> Dict[str, Any]:
    """Load configuration from JSON file."""
    with open(path, "r") as f:
        user_config = json.load(f)
    config = get_default_config()
    config.update(user_config)
    return config


def save_config(config: Dict[str, Any], path: str) -> None:
    """Save configuration to JSON file."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(config, f, indent=2, default=str)


def validate_config(config: Dict[str, Any]) -> bool:
    """Validate configuration parameters."""
    required_keys = ["d_latent", "n_layers", "n_heads", "batch_size"]
    for key in required_keys:
        if key not in config:
            raise ValueError(f"Missing required config key: {key}")
    
    if config["d_latent"] % config["n_heads"] != 0:
        raise ValueError(
            f"d_latent ({config['d_latent']}) must be divisible by n_heads ({config['n_heads']})"
        )
    
    return True
