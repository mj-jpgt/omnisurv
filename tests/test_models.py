"""
Tests for OmniSurv Models
=========================
"""

import pytest
import torch
import numpy as np


class TestSemanticTokenizer:
    """Tests for SemanticTokenizer."""
    
    def test_tokenizer_init(self):
        from omnisurv.models.tokenizer import SemanticTokenizer
        
        tokenizer = SemanticTokenizer(d_latent=128, n_cancers=33)
        assert tokenizer.d_latent == 128
    
    def test_tokenizer_forward(self):
        from omnisurv.models.tokenizer import SemanticTokenizer
        
        tokenizer = SemanticTokenizer(d_latent=128, n_cancers=33)
        
        batch = {
            "cancer_type_id": torch.tensor([0, 1, 2]),
            "clinical": torch.randn(3, 100),
            "rna": torch.randn(3, 50),
        }
        
        tokens, mask = tokenizer(batch, device="cpu")
        
        assert tokens.shape[0] == 3  # Batch size
        assert tokens.shape[2] == 128  # d_latent
        assert mask.shape[0] == 3


class TestFoundationModel:
    """Tests for MetaInterSurvFoundation."""
    
    def test_model_init(self):
        from omnisurv.models.foundation import MetaInterSurvFoundation
        
        model = MetaInterSurvFoundation(
            d_latent=128,
            n_cancers=33,
            n_layers=2,
            n_heads=4,
        )
        
        assert model.d_latent == 128
        assert model.n_cancers == 33
    
    def test_model_forward_survival(self):
        from omnisurv.models.foundation import MetaInterSurvFoundation
        
        model = MetaInterSurvFoundation(d_latent=128, n_cancers=10)
        model.eval()
        
        batch = {
            "cancer_type_id": torch.tensor([0, 1, 2]),
            "clinical": torch.randn(3, 100),
            "times": torch.tensor([100.0, 200.0, 300.0]),
            "events": torch.tensor([1.0, 0.0, 1.0]),
        }
        
        with torch.no_grad():
            risk = model(batch, device="cpu", mode="survival")
        
        assert risk.shape == (3,)
        assert not torch.isnan(risk).any()
    
    def test_model_forward_embed(self):
        from omnisurv.models.foundation import MetaInterSurvFoundation
        
        model = MetaInterSurvFoundation(d_latent=128, n_cancers=10)
        model.eval()
        
        batch = {
            "cancer_type_id": torch.tensor([0, 1]),
            "clinical": torch.randn(2, 100),
        }
        
        with torch.no_grad():
            emb = model(batch, device="cpu", mode="embed")
        
        assert emb.shape == (2, 128)
        # Check L2 normalized
        norms = torch.norm(emb, dim=1)
        assert torch.allclose(norms, torch.ones(2), atol=1e-5)


class TestEncoders:
    """Tests for modality encoders."""
    
    def test_value_encoder(self):
        from omnisurv.models.encoders import ImprovedValueEncoder
        
        encoder = ImprovedValueEncoder(max_features=100, d_out=128)
        
        x = torch.randn(4, 100)
        out = encoder(x)
        
        assert out.shape == (4, 128)
    
    def test_value_encoder_nan_handling(self):
        from omnisurv.models.encoders import ImprovedValueEncoder
        
        encoder = ImprovedValueEncoder(max_features=100, d_out=128)
        
        x = torch.randn(4, 100)
        x[0, 10] = float("nan")
        x[1, 20:30] = float("nan")
        
        out = encoder(x)
        
        assert out.shape == (4, 128)
        assert not torch.isnan(out).any()
    
    def test_wsi_encoder(self):
        from omnisurv.models.encoders import ImprovedWSIEncoder
        
        encoder = ImprovedWSIEncoder(tile_dim=1536, d_out=128)
        
        tiles = torch.randn(2, 100, 1536)  # 2 patients, 100 tiles each
        out = encoder(tiles)
        
        assert out.shape == (2, 128)


class TestLosses:
    """Tests for loss functions."""
    
    def test_cox_loss(self):
        from omnisurv.models.heads import CoxLoss
        
        loss_fn = CoxLoss()
        
        risk = torch.tensor([1.0, 0.5, 0.2, 0.8])
        times = torch.tensor([100.0, 200.0, 150.0, 50.0])
        events = torch.tensor([1.0, 0.0, 1.0, 1.0])
        
        loss = loss_fn(risk, times, events)
        
        assert loss.shape == ()
        assert not torch.isnan(loss)
        assert loss > 0
    
    def test_vicreg_loss(self):
        from omnisurv.models.losses import VICRegLoss
        
        loss_fn = VICRegLoss()
        
        z1 = torch.randn(32, 128)
        z2 = torch.randn(32, 128)
        
        result = loss_fn(z1, z2)
        
        assert "loss" in result
        assert not torch.isnan(result["loss"])


class TestMetrics:
    """Tests for evaluation metrics."""
    
    def test_c_index(self):
        from omnisurv.evaluation.metrics import compute_c_index
        
        # Perfect prediction
        risks = np.array([3.0, 2.0, 1.0])
        times = np.array([100.0, 200.0, 300.0])
        events = np.array([1, 1, 1])
        
        c_index = compute_c_index(risks, times, events)
        
        assert 0.9 <= c_index <= 1.0
    
    def test_c_index_random(self):
        from omnisurv.evaluation.metrics import compute_c_index
        
        np.random.seed(42)
        risks = np.random.randn(100)
        times = np.random.exponential(100, 100)
        events = np.random.binomial(1, 0.7, 100)
        
        c_index = compute_c_index(risks, times, events)
        
        # Random should be around 0.5
        assert 0.3 <= c_index <= 0.7


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
