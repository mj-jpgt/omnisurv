"""
Example: Train OmniSurv Model
=============================

This script demonstrates how to train the OmniSurv foundation model
on TCGA data for pan-cancer survival prediction.
"""

import torch
import pandas as pd
from pathlib import Path

from omnisurv import CONFIG, set_seed
from omnisurv.models import MetaInterSurvFoundation
from omnisurv.data import (
    FoundationDataset,
    OmicsDataStore,
    create_semantic_splits,
    collate_fn,
    ensure_rag,
)
from omnisurv.training import SurvivalFinetuner
from omnisurv.evaluation import evaluate_survival
from omnisurv.utils import save_checkpoint, save_results, get_run_dir


def main():
    # Set seed for reproducibility
    set_seed(CONFIG["seed"])
    
    device = CONFIG["device"]
    print(f"Using device: {device}")
    
    # Create output directory
    run_dir = get_run_dir(CONFIG["output_dir"], prefix="omnisurv")
    print(f"Output directory: {run_dir}")
    
    # Load survival labels
    print("\nLoading survival data...")
    surv_df = pd.read_parquet(CONFIG["survival_path"])
    print(f"  Loaded {len(surv_df)} patients")
    
    # Build cancer type mapping
    cancer_types = surv_df["cancer_type"].unique().tolist()
    cancer_to_id = {c: i for i, c in enumerate(sorted(cancer_types))}
    id_to_cancer = {i: c for c, i in cancer_to_id.items()}
    print(f"  Found {len(cancer_types)} cancer types")
    
    # Load omics data
    print("\nLoading omics data...")
    omics_store = OmicsDataStore(CONFIG)
    omics_store.load()
    
    # Generate/load RAG embeddings
    print("\nPreparing RAG embeddings...")
    bio_path, text_path = ensure_rag(CONFIG, cancer_types)
    
    # Create train/val/test splits
    print("\nCreating data splits...")
    train_ids, val_ids, test_ids, tier_labels = create_semantic_splits(
        surv_df, cancer_to_id, val_frac=0.1, seed=CONFIG["seed"]
    )
    
    # Create datasets
    print("\nCreating datasets...")
    train_dataset = FoundationDataset(
        train_ids, cancer_to_id, surv_df, omics_store
    )
    val_dataset = FoundationDataset(
        val_ids, cancer_to_id, surv_df, omics_store
    )
    test_dataset = FoundationDataset(
        test_ids, cancer_to_id, surv_df, omics_store
    )
    
    print(f"  Train: {len(train_dataset)} patients")
    print(f"  Val:   {len(val_dataset)} patients")
    print(f"  Test:  {len(test_dataset)} patients")
    
    # Create data loaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=CONFIG["num_workers"],
        pin_memory=CONFIG["pin_memory"],
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=CONFIG["num_workers"],
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=CONFIG["num_workers"],
    )
    
    # Initialize model
    print("\nInitializing model...")
    model = MetaInterSurvFoundation(
        d_latent=CONFIG["d_latent"],
        n_cancers=len(cancer_to_id),
        n_layers=CONFIG["n_layers"],
        n_heads=CONFIG["n_heads"],
        dropout=CONFIG["dropout"],
        use_context_token2=True,
        wsi_tile_dim=CONFIG["wsi_tile_dim"],
    )
    model.to(device)
    
    # Load RAG context
    model.load_rag_context(
        bio_npy_path=bio_path,
        text_npy_path=text_path,
        current_map=cancer_to_id,
    )
    
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {n_params:,}")
    
    # Train model
    print("\nTraining model...")
    finetuner = SurvivalFinetuner(model, CONFIG, device)
    history = finetuner.train(train_loader, val_loader)
    
    print(f"\nBest validation C-index: {history['best_val_c']:.4f}")
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_results = evaluate_survival(
        model, test_loader, device,
        id_to_cancer=id_to_cancer,
        tier_labels=tier_labels,
    )
    
    print(f"\nTest Results:")
    print(f"  C-index: {test_results['c_index']:.4f}")
    print(f"  95% CI: [{test_results['c_index_ci_lower']:.4f}, "
          f"{test_results['c_index_ci_upper']:.4f}]")
    
    if "per_cancer" in test_results:
        print(f"\nPer-Cancer Results:")
        for cancer, metrics in sorted(
            test_results["per_cancer"].items(),
            key=lambda x: -x[1]["c_index"]
        ):
            print(f"  {cancer}: {metrics['c_index']:.4f} (n={metrics['n']})")
    
    # Save results
    results = {
        "config": CONFIG,
        "history": history,
        "test_results": test_results,
        "cancer_to_id": cancer_to_id,
        "tier_labels": tier_labels,
    }
    save_results(results, run_dir / "results.json")
    
    # Save model
    save_checkpoint(
        run_dir / "model_final.pth",
        model,
        config=CONFIG,
        extra={
            "cancer_to_id": cancer_to_id,
            "best_val_c": history["best_val_c"],
        },
    )
    
    print(f"\nTraining complete! Results saved to {run_dir}")


if __name__ == "__main__":
    main()
