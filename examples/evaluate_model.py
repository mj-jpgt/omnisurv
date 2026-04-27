"""
Example: Evaluate OmniSurv Model
================================

This script demonstrates how to load a trained OmniSurv model
and run comprehensive evaluation.
"""

import torch
import pandas as pd
from pathlib import Path
import argparse

from omnisurv import CONFIG, set_seed
from omnisurv.models import MetaInterSurvFoundation
from omnisurv.data import (
    FoundationDataset,
    OmicsDataStore,
    collate_fn,
)
from omnisurv.evaluation import (
    evaluate_survival,
    evaluate_retrieval,
    evaluate_missing_modality_robustness,
)
from omnisurv.inference import HybridKNN, OODRouter
from omnisurv.utils import load_checkpoint, save_results


def main(args):
    set_seed(CONFIG["seed"])
    device = CONFIG["device"]
    
    # Load checkpoint
    print(f"Loading checkpoint from {args.checkpoint}...")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    
    cancer_to_id = checkpoint.get("cancer_to_id", {})
    id_to_cancer = {i: c for c, i in cancer_to_id.items()}
    
    # Initialize model
    model = MetaInterSurvFoundation(
        d_latent=CONFIG["d_latent"],
        n_cancers=len(cancer_to_id),
        n_layers=CONFIG["n_layers"],
        n_heads=CONFIG["n_heads"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    
    print(f"Loaded model with {len(cancer_to_id)} cancer types")
    
    # Load data
    print("\nLoading data...")
    surv_df = pd.read_parquet(CONFIG["survival_path"])
    omics_store = OmicsDataStore(CONFIG)
    omics_store.load()
    
    # Create test dataset (using all data for demo)
    test_ids = surv_df["patient_id"].tolist()
    test_dataset = FoundationDataset(
        test_ids, cancer_to_id, surv_df, omics_store
    )
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=CONFIG["batch_size"],
        shuffle=False,
        collate_fn=collate_fn,
    )
    
    print(f"Test set: {len(test_dataset)} patients")
    
    # Encode all patients
    print("\nEncoding patients...")
    embeddings, times, events, cancers = model.encode_dataset(
        test_loader, device, normalize=True
    )
    print(f"Embeddings shape: {embeddings.shape}")
    
    # Survival evaluation
    print("\nRunning survival evaluation...")
    surv_results = evaluate_survival(
        model, test_loader, device,
        id_to_cancer=id_to_cancer,
    )
    print(f"C-index: {surv_results['c_index']:.4f}")
    
    # Retrieval evaluation
    print("\nRunning retrieval evaluation...")
    retrieval_results = evaluate_retrieval(embeddings, cancers)
    for k, v in retrieval_results.items():
        print(f"  {k}: {v:.4f}")
    
    # Robustness evaluation
    print("\nRunning robustness evaluation...")
    robust_results = evaluate_missing_modality_robustness(
        model, test_loader, device
    )
    print(f"Baseline C-index: {robust_results['baseline']:.4f}")
    for mod in ["wsi", "clinical", "rna", "cnv", "snv"]:
        delta = robust_results.get(f"delta_{mod}", 0)
        print(f"  Drop {mod}: delta = {delta:+.4f}")
    
    # kNN augmentation
    if args.use_knn:
        print("\nRunning kNN-augmented evaluation...")
        
        # Split for kNN (use first 80% as gallery)
        n_gallery = int(len(embeddings) * 0.8)
        gallery_emb = embeddings[:n_gallery]
        query_emb = embeddings[n_gallery:]
        
        # Fit kNN
        knn = HybridKNN(k=50, temperature=0.5)
        
        # Get model risks
        model_risks = []
        with torch.no_grad():
            for batch in test_loader:
                batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                         for k, v in batch.items()}
                risk = model(batch, device, mode="survival")
                model_risks.extend(risk.cpu().numpy().tolist())
        
        import numpy as np
        model_risks = np.array(model_risks)
        
        knn.fit(
            gallery_emb,
            model_risks[:n_gallery],
            times[:n_gallery],
            events[:n_gallery],
        )
        
        # Predict with kNN
        knn_risks = knn.predict(query_emb, model_risks[n_gallery:])
        
        from omnisurv.evaluation.metrics import compute_c_index
        knn_c = compute_c_index(knn_risks, times[n_gallery:], events[n_gallery:])
        model_c = compute_c_index(model_risks[n_gallery:], times[n_gallery:], events[n_gallery:])
        
        print(f"Model-only C-index: {model_c:.4f}")
        print(f"kNN-augmented C-index: {knn_c:.4f}")
    
    # Save results
    results = {
        "survival": surv_results,
        "retrieval": retrieval_results,
        "robustness": robust_results,
    }
    
    output_path = Path(args.checkpoint).parent / "eval_results.json"
    save_results(results, output_path)
    print(f"\nResults saved to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate OmniSurv model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--use-knn",
        action="store_true",
        help="Run kNN-augmented evaluation",
    )
    args = parser.parse_args()
    main(args)
