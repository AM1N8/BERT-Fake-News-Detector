"""
Unit tests for data preprocessing module.
"""

import pytest
import pandas as pd
import torch
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).parent.parent))

from src.data_preprocessing import DataPreprocessor, FakeNewsDataset


class TestDataPreprocessor:
    """Test suite for DataPreprocessor class."""
    
    @pytest.fixture
    def preprocessor(self):
        """Create a preprocessor instance for testing."""
        return DataPreprocessor(
            tokenizer_name="distilbert-base-uncased",
            max_length=128
        )
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        return pd.DataFrame({
            "text": [
                "This is a fake news article about aliens!",
                "This is a real news article about politics.",
                "Breaking: You won't believe this!",
                "Scientists discover new planet."
            ],
            "label": [0, 1, 0, 1]
        })
    
    def test_initialization(self, preprocessor):
        """Test preprocessor initialization."""
        assert preprocessor.tokenizer_name == "distilbert-base-uncased"
        assert preprocessor.max_length == 128
        assert preprocessor.tokenizer is not None
    
    def test_clean_text(self, preprocessor):
        """Test text cleaning functionality."""
        # Test URL removal
        text = "Check this out http://example.com"
        cleaned = preprocessor.clean_text(text)
        assert "http" not in cleaned
        
        # Test mention removal
        text = "Hello @user how are you?"
        cleaned = preprocessor.clean_text(text)
        assert "@user" not in cleaned
        
        # Test hashtag removal
        text = "This is #trending news"
        cleaned = preprocessor.clean_text(text)
        assert "#trending" not in cleaned
        
        # Test lowercase conversion
        text = "THIS IS UPPERCASE"
        cleaned = preprocessor.clean_text(text)
        assert cleaned == cleaned.lower()
    
    def test_create_splits(self, preprocessor, sample_data):
        """Test data splitting."""
        preprocessor.data = sample_data
        
        train, val, test = preprocessor.create_splits(
            test_size=0.25,
            val_size=0.25,
            random_state=42
        )
        
        # Check that splits exist
        assert len(train) > 0
        assert len(val) > 0
        assert len(test) > 0
        
        # Check total samples
        assert len(train) + len(val) + len(test) == len(sample_data)
        
        # Check columns
        assert "text" in train.columns
        assert "label" in train.columns
    
    def test_tokenize_data(self, preprocessor):
        """Test tokenization."""
        texts = ["This is a test", "Another test"]
        labels = [0, 1]
        
        encodings = preprocessor.tokenize_data(texts, labels)
        
        # Check output structure
        assert "input_ids" in encodings
        assert "attention_mask" in encodings
        assert "labels" in encodings
        
        # Check shapes
        assert encodings["input_ids"].shape[0] == 2
        assert encodings["attention_mask"].shape[0] == 2
        assert encodings["labels"].shape[0] == 2
        
        # Check types
        assert isinstance(encodings["input_ids"], torch.Tensor)
        assert isinstance(encodings["attention_mask"], torch.Tensor)
        assert isinstance(encodings["labels"], torch.Tensor)


class TestFakeNewsDataset:
    """Test suite for FakeNewsDataset class."""
    
    @pytest.fixture
    def sample_encodings(self):
        """Create sample encodings for testing."""
        return {
            "input_ids": torch.randint(0, 1000, (10, 128)),
            "attention_mask": torch.ones(10, 128),
            "labels": torch.randint(0, 2, (10,))
        }
    
    def test_dataset_creation(self, sample_encodings):
        """Test dataset creation."""
        dataset = FakeNewsDataset(sample_encodings)
        assert len(dataset) == 10
    
    def test_dataset_getitem(self, sample_encodings):
        """Test dataset item retrieval."""
        dataset = FakeNewsDataset(sample_encodings)
        item = dataset[0]
        
        assert "input_ids" in item
        assert "attention_mask" in item
        assert "labels" in item
        
        assert item["input_ids"].shape == (128,)
        assert item["attention_mask"].shape == (128,)
        assert item["labels"].shape == ()


def test_text_cleaning_edge_cases():
    """Test edge cases in text cleaning."""
    preprocessor = DataPreprocessor()
    
    # Empty string
    assert preprocessor.clean_text("") == ""
    
    # None input
    assert preprocessor.clean_text(None) == ""
    
    # Only special characters
    result = preprocessor.clean_text("!@#$%^&*()")
    assert len(result) == 0 or result.isspace()
    
    # Multiple spaces
    result = preprocessor.clean_text("too    many     spaces")
    assert "    " not in result


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
