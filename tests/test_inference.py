"""
Unit tests for inference module.
"""

import pytest
import torch
import tempfile
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.model import FakeNewsDetector
from src.inference import FakeNewsPredictor


class TestFakeNewsPredictor:
    """Test suite for FakeNewsPredictor class."""
    
    @pytest.fixture
    def temp_model_path(self):
        """Create a temporary model checkpoint for testing."""
        # Create a simple model
        model = FakeNewsDetector("distilbert-base-uncased", num_labels=2)
        
        # Create temporary file
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".pt")
        
        # Save checkpoint
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "config": {
                "model": {
                    "name": "distilbert-base-uncased",
                    "num_labels": 2,
                    "dropout": 0.1
                }
            }
        }
        torch.save(checkpoint, temp_file.name)
        
        yield temp_file.name
        
        # Cleanup
        Path(temp_file.name).unlink()
    
    @pytest.fixture
    def predictor(self, temp_model_path):
        """Create a predictor instance for testing."""
        return FakeNewsPredictor(
            model_path=temp_model_path,
            tokenizer_name="distilbert-base-uncased",
            max_length=128
        )
    
    def test_predictor_initialization(self, predictor):
        """Test predictor initialization."""
        assert predictor.model is not None
        assert predictor.tokenizer is not None
        assert predictor.max_length == 128
    
    def test_single_prediction(self, predictor):
        """Test single text prediction."""
        text = "This is a test article about politics."
        result = predictor.predict(text)
        
        # Check result structure
        assert "prediction" in result
        assert "label" in result
        assert "confidence" in result
        assert "fake_probability" in result
        assert "real_probability" in result
        
        # Check value ranges
        assert result["prediction"] in [0, 1]
        assert result["label"] in ["Fake", "Real"]
        assert 0 <= result["confidence"] <= 1
        assert 0 <= result["fake_probability"] <= 1
        assert 0 <= result["real_probability"] <= 1
        
        # Probabilities should sum to ~1
        prob_sum = result["fake_probability"] + result["real_probability"]
        assert abs(prob_sum - 1.0) < 0.01
    
    def test_batch_prediction(self, predictor):
        """Test batch prediction."""
        texts = [
            "First test article",
            "Second test article",
            "Third test article"
        ]
        
        results = predictor.predict_batch(texts, batch_size=2)
        
        assert len(results) == 3
        
        for result in results:
            assert "prediction" in result
            assert "label" in result
            assert "confidence" in result
    
    def test_confidence_score(self, predictor):
        """Test confidence score extraction."""
        text = "Test article"
        confidence = predictor.get_confidence_score(text)
        
        assert isinstance(confidence, float)
        assert 0 <= confidence <= 1
    
    def test_explain_prediction(self, predictor):
        """Test prediction explanation."""
        text = "This is a test article"
        result = predictor.explain_prediction(text, num_words=5)
        
        assert "important_tokens" in result
        assert "explanation" in result
        assert len(result["important_tokens"]) > 0
    
    def test_preprocess_text(self, predictor):
        """Test text preprocessing."""
        text = "Test article"
        inputs = predictor.preprocess_text(text)
        
        assert "input_ids" in inputs
        assert "attention_mask" in inputs
        assert inputs["input_ids"].shape[1] == predictor.max_length
        assert inputs["attention_mask"].shape[1] == predictor.max_length


def test_batch_prediction_different_lengths(temp_model_path):
    """Test batch prediction with texts of different lengths."""
    predictor = FakeNewsPredictor(
        model_path=temp_model_path,
        tokenizer_name="distilbert-base-uncased"
    )
    
    texts = [
        "Short",
        "This is a medium length article about various topics",
        "This is a very long article " * 50  # Very long text
    ]
    
    results = predictor.predict_batch(texts)
    assert len(results) == 3


def test_empty_text_handling(temp_model_path):
    """Test handling of empty or whitespace text."""
    predictor = FakeNewsPredictor(
        model_path=temp_model_path,
        tokenizer_name="distilbert-base-uncased"
    )
    
    # Should not crash
    result = predictor.predict("")
    assert result is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
