"""
OmniSurv - Evaluation from Cached Embeddings
=============================================

This script evaluates using PRECOMPUTED embeddings from checkpoint.
NO data loading, NO model inference, NO training - just metrics.

Usage:
    python omnisurv/evaluate_from_cache.py --checkpoint path/to/checkpoint
"""

import sys
from pathlib import Path
import argparse
import json
import pickle
import numpy as np

# Add parent to path
sys.path.append(str(Path(__file__).parent.parent))


def load_cached_data(ckpt_dir: Path):
    """Load precomputed embeddings and labels from checkpoint"""
    print(f"\n{'='*70}")
    print("Loading Cached Data from Checkpoint")
    print(f"{'='*70}")
    
    # Load patient_level_data.pkl
    pkl_path = ckpt_dir / "patient_level_data.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"Cached data not found: {pkl_path}")
    
    print(f"Loading {pkl_path}...")
    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)
    
    print(f"✓ Loaded cached data")
    print(f"  Keys: {list(data.keys())}")
    
    # Check what's in the data
    for key, val in data.items():
        if isinstance(val, np.ndarray):
            print(f"  {key}: shape={val.shape}, dtype={val.dtype}")
        elif isinstance(val, list):
            print(f"  {key}: list with {len(val)} items")
        else:
            print(f"  {key}: {type(val)}")
    
    return data


def compute_metrics_from_cache(data):
    """Compute evaluation metrics from cached embeddings"""
    print(f"\n{'='*70}")
    print("Computing Metrics from Cached Data")
    print(f"{'='*70}")
    
    try:
        from sksurv.metrics import concordance_index_censored
    except ImportError:
        print("⚠️ scikit-survival not installed, using simple C-index")
        from lifelines.utils import concordance_index
        
        def concordance_index_censored(event, time, estimate):
            c = concordance_index(time, -estimate, event)
            return (c, None, None, None, None)
    
    # Check if data has train/val/test splits
    if 'train' in data and 'test' in data:
        print("Data has train/val/test splits")
        print(f"  Train keys: {list(data['train'].keys())}")
        print(f"  Test keys: {list(data['test'].keys())}")
        
        # Use test split for evaluation
        test_data = data['test']
        embeddings = test_data.get('embeddings')
        if embeddings is None:
            embeddings = test_data.get('emb')
        risks = test_data.get('risks')
        times = test_data.get('times')
        events = test_data.get('events')
        cancers = test_data.get('cancers')
        pids = test_data.get('pids')
    else:
        # Extract data directly
        embeddings = data.get('embeddings')
        if embeddings is None:
            embeddings = data.get('emb')
        risks = data.get('risks')
        times = data.get('times')
        events = data.get('events')
        cancers = data.get('cancers')
        pids = data.get('pids')
    
    if embeddings is None:
        raise ValueError("No embeddings found in cached data")
    if risks is None:
        raise ValueError("No risks found in cached data")
    if times is None:
        raise ValueError("No times found in cached data")
    if events is None:
        raise ValueError("No events found in cached data")
    
    print(f"Data loaded:")
    print(f"  Patients: {len(pids) if pids else len(times)}")
    print(f"  Embeddings: {embeddings.shape}")
    print(f"  Risks: {risks.shape if hasattr(risks, 'shape') else len(risks)}")
    
    # Compute C-index
    events_bool = events.astype(bool) if hasattr(events, 'astype') else np.array(events, dtype=bool)
    times_arr = np.array(times) if not isinstance(times, np.ndarray) else times
    risks_arr = np.array(risks) if not isinstance(risks, np.ndarray) else risks
    
    c_index = concordance_index_censored(
        events_bool,
        times_arr,
        -risks_arr  # Negative because higher risk = worse survival
    )[0]
    
    print(f"\n✓ C-index: {c_index:.4f}")
    
    # Compute per-cancer metrics if available
    if cancers is not None:
        unique_cancers = np.unique(cancers)
        print(f"\nPer-cancer C-index:")
        
        per_cancer_c = {}
        for cancer_id in unique_cancers:
            mask = cancers == cancer_id
            if mask.sum() < 10:
                continue
            
            c_cancer = concordance_index_censored(
                events_bool[mask],
                times_arr[mask],
                -risks_arr[mask]
            )[0]
            
            per_cancer_c[int(cancer_id)] = float(c_cancer)
            print(f"  Cancer {cancer_id}: {c_cancer:.4f} (n={mask.sum()})")
    
    results = {
        "c_index": float(c_index),
        "n_patients": int(len(times_arr)),
        "n_events": int(events_bool.sum()),
        "n_censored": int((~events_bool).sum()),
        "embedding_dim": int(embeddings.shape[1]) if len(embeddings.shape) > 1 else None,
    }
    
    if cancers is not None:
        results["n_cancers"] = int(len(unique_cancers))
        results["per_cancer_c_index"] = per_cancer_c
    
    return results


def main():
    parser = argparse.ArgumentParser(description='OmniSurv Evaluation from Cache')
    parser.add_argument('--checkpoint', required=True, help='Checkpoint directory')
    parser.add_argument('--output', default='omnisurv_cache_results.json', help='Output file')
    args = parser.parse_args()
    
    ckpt_dir = Path(args.checkpoint)
    
    print("=" * 70)
    print("OmniSurv Evaluation - FROM CACHED EMBEDDINGS")
    print("=" * 70)
    print(f"Checkpoint: {ckpt_dir}")
    print(f"Output: {args.output}")
    print("=" * 70)
    
    # Load cached data
    data = load_cached_data(ckpt_dir)
    
    # Compute metrics
    results = compute_metrics_from_cache(data)
    
    # Save results
    output_path = Path(args.output)
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n✓ Results saved to {output_path}")
    print("=" * 70)
    print("Evaluation Complete")
    print("=" * 70)
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
