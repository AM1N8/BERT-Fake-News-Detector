"""
Unit tests for model module.
"""

import pytest
import torch
import torch.nn as nn
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.model import FakeNewsDetector, EnsembleFakeNewsDetector


class TestFakeNewsDetector:
    """Test suite for FakeNewsDetector class."""
    
    @pytest.fixture
    def model(self):
        """Create a model instance for testing."""
        return FakeNewsDetector(
            model_name="distilbert-base-uncased",
            num_labels=2,
            dropout=0.1
        )
    
    def test_model_initialization(self, model):
        """Test model initialization."""
        assert model.model_name == "distilbert-base-uncased"
        assert model.num_labels == 2
        assert model.transformer is not None
        assert model.classifier is not None
    
    def test_forward_pass(self, model):
        """Test forward pass through the model."""
        batch_size = 4
        seq_len = 128
        
        input_ids = torch.randint(0, 30522, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)
        labels = torch.randint(0, 2, (batch_size,))
        
        logits, loss = model(input_ids, attention_mask, labels)
        
        # Check output shapes
        assert logits.shape == (batch_size, 2)
        assert loss is not None
        assert isinstance(loss.item(), float)
    
    def test_forward_without_labels(self, model):
        """Test forward pass without labels."""
        batch_size = 4
        seq_len = 128
        
        input_ids = torch.randint(0, 30522, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)
        
        logits, loss = model(input_ids, attention_mask)
        
        assert logits.shape == (batch_size, 2)
        assert loss is None
    
    def test_model_summary(self, model):
        """Test model summary generation."""
        summary = model.get_model_summary()
        
        assert "model_name" in summary
        assert "num_labels" in summary
        assert "total_parameters" in summary
        assert "trainable_parameters" in summary
        assert summary["total_parameters"] > 0
        assert summary["trainable_parameters"] > 0
    
    def test_freeze_base_layers(self):
        """Test layer freezing functionality."""
        model = FakeNewsDetector(
            model_name="distilbert-base-uncased",
            freeze_layers=2
        )
        
        summary = model.get_model_summary()
        
        # Some parameters should be frozen
        assert summary["frozen_parameters"] > 0
        assert summary["trainable_parameters"] < summary["total_parameters"]
    
    def test_output_range(self, model):
        """Test that model outputs are in valid range."""
        batch_size = 2
        seq_len = 64
        
        input_ids = torch.randint(0, 30522, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)
        
        logits, _ = model(input_ids, attention_mask)
        
        # Logits should be finite
        assert torch.isfinite(logits).all()
        
        # Probabilities should sum to 1
        probs = torch.softmax(logits, dim=-1)
        assert torch.allclose(probs.sum(dim=-1), torch.ones(batch_size))


class TestEnsembleFakeNewsDetector:
    """Test suite for EnsembleFakeNewsDetector class."""
    
    @pytest.fixture
    def ensemble_model(self):
        """Create an ensemble model for testing."""
        models = [
            FakeNewsDetector("distilbert-base-uncased", num_labels=2),
            FakeNewsDetector("distilbert-base-uncased", num_labels=2)
        ]
        return EnsembleFakeNewsDetector(models)
    
    def test_ensemble_initialization(self, ensemble_model):
        """Test ensemble initialization."""
        assert ensemble_model.num_models == 2
        assert len(ensemble_model.models) == 2
    
    def test_ensemble_forward(self, ensemble_model):
        """Test ensemble forward pass."""
        batch_size = 2
        seq_len = 64
        
        input_ids = torch.randint(0, 30522, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)
        labels = torch.randint(0, 2, (batch_size,))
        
        logits, loss = ensemble_model(input_ids, attention_mask, labels)
        
        assert logits.shape == (batch_size, 2)
        assert loss is not None


def test_model_device_transfer():
    """Test model transfer to different devices."""
    model = FakeNewsDetector("distilbert-base-uncased")
    
    # Test CPU
    model.to("cpu")
    assert next(model.parameters()).device.type == "cpu"
    
    # Test CUDA if available
    if torch.cuda.is_available():
        model.to("cuda")
        assert next(model.parameters()).device.type == "cuda"


def test_model_eval_mode():
    """Test model evaluation mode."""
    model = FakeNewsDetector("distilbert-base-uncased")
    
    model.eval()
    assert not model.training
    
    model.train()
    assert model.training


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
