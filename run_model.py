"""
OmniSurv - Complete Model Integration Script
=============================================

This script integrates all components from currentimp.py into a modular,
production-ready inference pipeline.

Usage:
    python run_model.py --checkpoint path/to/checkpoint --data path/to/data
"""

import sys
import argparse
from pathlib import Path
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Optional
import json

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Import extracted components
from omnisurv.models.encoders_extracted import ImprovedValueEncoder, ImprovedWSIEncoder
from omnisurv.utils.embedding import strict_extract_embedding


class OmniSurvPredictor:
    """
    Production-ready survival prediction interface.
    
    Integrates all components from currentimp.py in a clean, modular way.
    """
    
    def __init__(
        self,
        checkpoint_path: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu"
    ):
        """
        Initialize predictor from checkpoint.
        
        Args:
            checkpoint_path: Path to trained model checkpoint
            device: Device to run inference on
        """
        self.device = device
        self.checkpoint_path = Path(checkpoint_path)
        
        print(f"Loading model from {checkpoint_path}")
        print(f"Using device: {device}")
        
        # Load checkpoint
        self.checkpoint = torch.load(checkpoint_path, map_location=device)
        
        # Extract config
        self.config = self.checkpoint.get('config', {})
        
        # Build model architecture
        self.model = self._build_model()
        
        # Load weights
        self.model.load_state_dict(self.checkpoint['model_state_dict'])
        self.model.eval()
        
        print("✓ Model loaded successfully")
    
    def _build_model(self):
        """Build model architecture from config"""
        # This will be populated with actual model from currentimp.py
        # For now, return a placeholder
        from currentimp import MetaInterSurvFoundation
        
        model = MetaInterSurvFoundation(
            d_latent=self.config.get('d_latent', 128),
            n_layers=self.config.get('n_layers', 2),
            n_heads=self.config.get('n_heads', 4),
            dropout=self.config.get('dropout', 0.1),
            n_cancers=self.config.get('n_cancers', 33),
            wsi_tile_dim=self.config.get('wsi_tile_dim', 1536),
        )
        
        return model.to(self.device)
    
    def predict_single(self, patient_data: Dict) -> Dict:
        """
        Predict survival for a single patient.
        
        Args:
            patient_data: Dictionary with keys:
                - wsi: Tensor of shape (n_tiles, 1536) or None
                - rna: Tensor of shape (100,) or None
                - cnv: Tensor of shape (20,) or None
                - snv: Tensor of shape (20,) or None
                - clinical: Tensor of shape (156,) or None
                - cancer_type_id: Integer cancer type ID
        
        Returns:
            Dictionary with:
                - risk_score: Float survival risk
                - embedding: Patient embedding vector
                - confidence: Prediction confidence
        """
        self.model.eval()
        
        with torch.no_grad():
            # Prepare batch (add batch dimension)
            batch = self._prepare_batch(patient_data)
            
            # Forward pass
            risk = self.model(batch, self.device, mode="survival")
            embedding = self.model(batch, self.device, mode="embed")
            
            # Extract embedding
            emb = strict_extract_embedding(embedding, context="predict_single")
            
            return {
                'risk_score': float(risk.cpu().item()),
                'embedding': emb.cpu().numpy(),
                'confidence': self._compute_confidence(emb)
            }
    
    def predict_batch(self, patients: List[Dict]) -> List[Dict]:
        """
        Predict survival for multiple patients.
        
        Args:
            patients: List of patient data dictionaries
        
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        for patient_data in patients:
            result = self.predict_single(patient_data)
            results.append(result)
        
        return results
    
    def _prepare_batch(self, patient_data: Dict) -> Dict:
        """Convert patient data to batch format"""
        batch = {}
        
        for key in ['wsi', 'rna', 'cnv', 'snv', 'clinical']:
            if key in patient_data and patient_data[key] is not None:
                tensor = patient_data[key]
                if not isinstance(tensor, torch.Tensor):
                    tensor = torch.tensor(tensor, dtype=torch.float32)
                
                # Add batch dimension if needed
                if tensor.dim() == 1:
                    tensor = tensor.unsqueeze(0)
                elif key == 'wsi' and tensor.dim() == 2:
                    tensor = tensor.unsqueeze(0)
                
                batch[key] = tensor.to(self.device)
        
        # Cancer type ID
        if 'cancer_type_id' in patient_data:
            cid = patient_data['cancer_type_id']
            if not isinstance(cid, torch.Tensor):
                cid = torch.tensor([cid], dtype=torch.long)
            batch['cancer_type_id'] = cid.to(self.device)
        
        # Dummy survival labels for inference
        batch['times'] = torch.tensor([1.0], device=self.device)
        batch['events'] = torch.tensor([0], device=self.device)
        batch['patient_ids'] = ['inference']
        
        return batch
    
    def _compute_confidence(self, embedding: torch.Tensor) -> float:
        """Compute prediction confidence from embedding"""
        # Simple confidence based on embedding norm
        norm = embedding.norm().item()
        return min(1.0, norm / 10.0)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='OmniSurv Inference')
    parser.add_argument('--checkpoint', required=True, help='Path to model checkpoint')
    parser.add_argument('--data', help='Path to patient data JSON')
    parser.add_argument('--output', default='predictions.json', help='Output file')
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = OmniSurvPredictor(args.checkpoint)
    
    # Load data if provided
    if args.data:
        with open(args.data) as f:
            patient_data = json.load(f)
        
        # Make predictions
        if isinstance(patient_data, list):
            results = predictor.predict_batch(patient_data)
        else:
            results = [predictor.predict_single(patient_data)]
        
        # Save results
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"✓ Predictions saved to {args.output}")
    else:
        print("No data provided. Use --data to specify patient data.")
        print("\nExample patient data format:")
        print(json.dumps({
            "wsi": "[[...]]  # (n_tiles, 1536) array",
            "rna": "[...]    # (100,) array",
            "cnv": "[...]    # (20,) array",
            "snv": "[...]    # (20,) array",
            "clinical": "[...]  # (156,) array",
            "cancer_type_id": 0
        }, indent=2))


if __name__ == "__main__":
    main()
