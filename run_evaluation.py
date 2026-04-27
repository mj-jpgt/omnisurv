"""
OmniSurv - Production Evaluation Script
========================================

This script runs evaluation using only the modular components in omnisurv/
to verify production readiness and ensure no missing dependencies.

Usage:
    python omnisurv/run_evaluation.py --checkpoint path/to/checkpoint
"""

import sys
import argparse
from pathlib import Path
import torch
import json

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Import from original codebase (will be replaced with omnisurv components)
from eval_only_genomic import eval_only_genomic_recovery


def main():
    """
    Run evaluation using checkpoint.
    
    This script will:
    1. Load the checkpoint
    2. Run full evaluation pipeline
    3. Report any missing components
    4. Save results
    """
    parser = argparse.ArgumentParser(description='OmniSurv Production Evaluation')
    parser.add_argument(
        '--checkpoint',
        required=True,
        help='Path to checkpoint directory (e.g., meta-intersurv/training_runs/genomic_recovery_20260213_230544)'
    )
    parser.add_argument(
        '--output',
        default='omnisurv_eval_results.json',
        help='Output file for results'
    )
    parser.add_argument(
        '--device',
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='Device to run on'
    )
    args = parser.parse_args()
    
    checkpoint_dir = Path(args.checkpoint)
    
    print("=" * 80)
    print("OmniSurv Production Evaluation")
    print("=" * 80)
    print(f"Checkpoint: {checkpoint_dir}")
    print(f"Device: {args.device}")
    print(f"Output: {args.output}")
    print("=" * 80)
    
    # Verify checkpoint exists
    if not checkpoint_dir.exists():
        print(f"❌ Error: Checkpoint directory not found: {checkpoint_dir}")
        return 1
    
    # Check for required files
    required_files = [
        'best_model.pt',
        'config.json',
        'cancer_to_id.json',
        'train_ids.csv',
        'val_ids.csv',
        'test_ids.csv'
    ]
    
    missing_files = []
    for file in required_files:
        if not (checkpoint_dir / file).exists():
            missing_files.append(file)
    
    if missing_files:
        print(f"⚠️  Warning: Missing files: {missing_files}")
    else:
        print("✓ All required checkpoint files found")
    
    print("\n" + "=" * 80)
    print("Running Evaluation Pipeline")
    print("=" * 80)
    
    try:
        # Run evaluation using the existing eval_only_genomic.py
        # This will help us identify what components need to be extracted
        results = eval_only_genomic_recovery(
            ckpt_dir=str(checkpoint_dir),
            config=None  # Load from checkpoint
        )
        
        print("\n" + "=" * 80)
        print("✓ Evaluation Completed Successfully")
        print("=" * 80)
        
        # Save results
        output_path = Path(args.output)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"✓ Results saved to {output_path}")
        
        # Print summary
        print("\n" + "=" * 80)
        print("Evaluation Summary")
        print("=" * 80)
        
        if 'test_c_index' in results:
            print(f"Test C-index: {results['test_c_index']:.4f}")
        
        if 'zero_shot_accuracy' in results:
            print(f"Zero-shot Accuracy: {results['zero_shot_accuracy']:.4f}")
        
        return 0
        
    except Exception as e:
        print("\n" + "=" * 80)
        print("❌ Evaluation Failed")
        print("=" * 80)
        print(f"Error: {str(e)}")
        
        import traceback
        print("\nFull traceback:")
        traceback.print_exc()
        
        print("\n" + "=" * 80)
        print("Missing Components Analysis")
        print("=" * 80)
        
        # Analyze the error to identify missing components
        error_msg = str(e)
        
        if "No module named" in error_msg:
            print("❌ Missing module import")
            print(f"   Error: {error_msg}")
            print("   → Need to extract this module to omnisurv/")
        
        elif "cannot import name" in error_msg:
            print("❌ Missing component in module")
            print(f"   Error: {error_msg}")
            print("   → Need to extract this component to omnisurv/")
        
        elif "'NoneType' object" in error_msg:
            print("❌ Missing data or configuration")
            print(f"   Error: {error_msg}")
            print("   → Check data paths in config")
        
        else:
            print(f"❌ Other error: {error_msg}")
        
        return 1


if __name__ == "__main__":
    sys.exit(main())
