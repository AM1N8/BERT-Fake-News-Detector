"""
Data Preprocessing Module for Fake News Detection

This module handles loading, cleaning, tokenizing, and preparing datasets
for BERT/DistilBERT-based fake news detection.
"""

import os
import re
import json
import pickle
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer
from torch.utils.data import Dataset
import torch
from tqdm import tqdm


class DataPreprocessor:
    """
    Comprehensive data preprocessing pipeline for fake news detection.
    
    Supports LIAR and FakeNewsNet datasets with text cleaning, tokenization,
    and train/val/test splitting.
    """
    
    def __init__(
        self,
        tokenizer_name: str = "distilbert-base-uncased",
        max_length: int = 512,
        cache_dir: Optional[str] = None
    ):
        """
        Initialize the data preprocessor.
        
        Args:
            tokenizer_name: HuggingFace tokenizer name
            max_length: Maximum sequence length for tokenization
            cache_dir: Directory for caching tokenizer
        """
        self.tokenizer_name = tokenizer_name
        self.max_length = max_length
        self.cache_dir = cache_dir
        self.tokenizer = AutoTokenizer.from_pretrained(
            tokenizer_name,
            cache_dir=cache_dir
        )
        self.data = None
        self.train_data = None
        self.val_data = None
        self.test_data = None
        
    def load_liar_dataset(self, data_dir: str) -> pd.DataFrame:
        """
        Load the LIAR dataset.
        
        Args:
            data_dir: Directory containing LIAR dataset files
            
        Returns:
            DataFrame with text and binary labels
        """
        liar_path = Path(data_dir) / "LIAR"
        
        # LIAR dataset typically has train.tsv, valid.tsv, test.tsv
        dfs = []
        for split in ["train.tsv", "valid.tsv", "test.tsv"]:
            file_path = liar_path / split
            if file_path.exists():
                df = pd.read_csv(
                    file_path,
                    sep="\t",
                    header=None,
                    names=[
                        "id", "label", "statement", "subject", "speaker",
                        "job", "state", "party", "barely_true_counts",
                        "false_counts", "half_true_counts", "mostly_true_counts",
                        "pants_on_fire_counts", "context"
                    ]
                )
                dfs.append(df)
        
        if not dfs:
            raise FileNotFoundError(f"No LIAR dataset files found in {liar_path}")
        
        # Combine all splits
        data = pd.concat(dfs, ignore_index=True)
        
        # Convert 6-class labels to binary (fake vs real)
        # fake: false, barely-true, pants-fire
        # real: true, mostly-true, half-true
        fake_labels = ["false", "barely-true", "pants-fire"]
        data["binary_label"] = data["label"].apply(
            lambda x: 0 if x in fake_labels else 1
        )
        
        # Use statement as text
        data = data[["statement", "binary_label"]].rename(
            columns={"statement": "text", "binary_label": "label"}
        )
        
        return data
    
    def load_fakenewsnet_dataset(self, data_dir: str) -> pd.DataFrame:
        """
        Load the FakeNewsNet dataset.
        
        Args:
            data_dir: Directory containing FakeNewsNet dataset
            
        Returns:
            DataFrame with text and binary labels
        """
        fakenewsnet_path = Path(data_dir) / "FakeNewsNet"
        
        data_list = []
        
        # FakeNewsNet has politifact and gossipcop subdirectories
        for source in ["politifact", "gossipcop"]:
            source_path = fakenewsnet_path / source
            if not source_path.exists():
                continue
                
            # Look for fake and real subdirectories
            for label_name, label_value in [("fake", 0), ("real", 1)]:
                label_path = source_path / label_name
                if not label_path.exists():
                    continue
                    
                # Read all JSON files
                for json_file in label_path.glob("*.json"):
                    try:
                        with open(json_file, "r", encoding="utf-8") as f:
                            article = json.load(f)
                            text = article.get("text", "") or article.get("title", "")
                            if text:
                                data_list.append({
                                    "text": text,
                                    "label": label_value
                                })
                    except Exception as e:
                        print(f"Error reading {json_file}: {e}")
                        continue
        
        if not data_list:
            raise FileNotFoundError(f"No FakeNewsNet data found in {fakenewsnet_path}")
        
        return pd.DataFrame(data_list)
    
    def load_dataset(self, dataset_name: str, data_dir: str) -> pd.DataFrame:
        """
        Load dataset by name.
        
        Args:
            dataset_name: Name of dataset ("liar" or "fakenewsnet")
            data_dir: Directory containing raw data
            
        Returns:
            DataFrame with text and labels
        """
        print(f"Loading {dataset_name} dataset from {data_dir}...")
        
        if dataset_name.lower() == "liar":
            self.data = self.load_liar_dataset(data_dir)
        elif dataset_name.lower() == "fakenewsnet":
            self.data = self.load_fakenewsnet_dataset(data_dir)
        else:
            raise ValueError(f"Unknown dataset: {dataset_name}")
        
        # Remove missing values
        self.data = self.data.dropna(subset=["text", "label"])
        
        # Remove duplicates
        self.data = self.data.drop_duplicates(subset=["text"])
        
        print(f"Loaded {len(self.data)} samples")
        print(f"Label distribution:\n{self.data['label'].value_counts()}")
        
        return self.data
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text
        """
        if not isinstance(text, str):
            return ""
        
        # Convert to lowercase
        text = text.lower()
        
        # Remove URLs
        text = re.sub(r'http\S+|www\.\S+', '', text)
        
        # Remove mentions and hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Remove email addresses
        text = re.sub(r'\S+@\S+', '', text)
        
        # Handle contractions (basic)
        contractions = {
            "won't": "will not",
            "can't": "cannot",
            "n't": " not",
            "'re": " are",
            "'s": " is",
            "'d": " would",
            "'ll": " will",
            "'ve": " have",
            "'m": " am"
        }
        for contraction, expansion in contractions.items():
            text = text.replace(contraction, expansion)
        
        # Remove special characters but keep basic punctuation
        text = re.sub(r'[^a-zA-Z0-9\s\.\,\!\?\-]', '', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def preprocess_data(self) -> pd.DataFrame:
        """
        Apply text cleaning to the dataset.
        
        Returns:
            DataFrame with cleaned text
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_dataset() first.")
        
        print("Cleaning text...")
        self.data["text"] = self.data["text"].apply(self.clean_text)
        
        # Remove empty texts after cleaning
        self.data = self.data[self.data["text"].str.len() > 0]
        
        print(f"After cleaning: {len(self.data)} samples")
        
        return self.data
    
    def create_splits(
        self,
        test_size: float = 0.15,
        val_size: float = 0.15,
        random_state: int = 42,
        stratify: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data into train, validation, and test sets.
        
        Args:
            test_size: Proportion of data for test set
            val_size: Proportion of data for validation set
            random_state: Random seed for reproducibility
            stratify: Whether to stratify by label
            
        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        if self.data is None:
            raise ValueError("No data loaded. Call load_dataset() first.")
        
        stratify_col = self.data["label"] if stratify else None
        
        # First split: separate test set
        train_val, test = train_test_split(
            self.data,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_col
        )
        
        # Second split: separate validation from training
        val_proportion = val_size / (1 - test_size)
        stratify_col_train = train_val["label"] if stratify else None
        
        train, val = train_test_split(
            train_val,
            test_size=val_proportion,
            random_state=random_state,
            stratify=stratify_col_train
        )
        
        self.train_data = train.reset_index(drop=True)
        self.val_data = val.reset_index(drop=True)
        self.test_data = test.reset_index(drop=True)
        
        print(f"\nDataset splits:")
        print(f"Train: {len(self.train_data)} samples")
        print(f"Validation: {len(self.val_data)} samples")
        print(f"Test: {len(self.test_data)} samples")
        
        return self.train_data, self.val_data, self.test_data
    
    def tokenize_data(
        self,
        texts: List[str],
        labels: List[int]
    ) -> Dict[str, torch.Tensor]:
        """
        Tokenize texts for BERT/DistilBERT.
        
        Args:
            texts: List of text strings
            labels: List of labels
            
        Returns:
            Dictionary with input_ids, attention_mask, and labels
        """
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        encodings["labels"] = torch.tensor(labels, dtype=torch.long)
        
        return encodings
    
    def save_processed_data(self, output_dir: str) -> None:
        """
        Save processed data to disk.
        
        Args:
            output_dir: Directory to save processed data
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save DataFrames
        self.train_data.to_csv(output_path / "train.csv", index=False)
        self.val_data.to_csv(output_path / "val.csv", index=False)
        self.test_data.to_csv(output_path / "test.csv", index=False)
        
        # Save tokenized data
        print("Tokenizing data...")
        
        train_encodings = self.tokenize_data(
            self.train_data["text"].tolist(),
            self.train_data["label"].tolist()
        )
        val_encodings = self.tokenize_data(
            self.val_data["text"].tolist(),
            self.val_data["label"].tolist()
        )
        test_encodings = self.tokenize_data(
            self.test_data["text"].tolist(),
            self.test_data["label"].tolist()
        )
        
        torch.save(train_encodings, output_path / "train_encodings.pt")
        torch.save(val_encodings, output_path / "val_encodings.pt")
        torch.save(test_encodings, output_path / "test_encodings.pt")
        
        # Save metadata
        metadata = {
            "tokenizer_name": self.tokenizer_name,
            "max_length": self.max_length,
            "num_train": len(self.train_data),
            "num_val": len(self.val_data),
            "num_test": len(self.test_data),
            "label_distribution": {
                "train": self.train_data["label"].value_counts().to_dict(),
                "val": self.val_data["label"].value_counts().to_dict(),
                "test": self.test_data["label"].value_counts().to_dict()
            }
        }
        
        with open(output_path / "metadata.json", "w") as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Processed data saved to {output_path}")
    
    def load_processed_data(self, input_dir: str) -> Tuple[Dict, Dict, Dict]:
        """
        Load previously processed data.
        
        Args:
            input_dir: Directory containing processed data
            
        Returns:
            Tuple of (train_encodings, val_encodings, test_encodings)
        """
        input_path = Path(input_dir)
        
        # Use weights_only=False for PyTorch 2.6+ compatibility with HuggingFace objects
        train_encodings = torch.load(input_path / "train_encodings.pt", weights_only=False)
        val_encodings = torch.load(input_path / "val_encodings.pt", weights_only=False)
        test_encodings = torch.load(input_path / "test_encodings.pt", weights_only=False)
        
        print(f"Loaded processed data from {input_path}")
        
        return train_encodings, val_encodings, test_encodings


class FakeNewsDataset(Dataset):
    """PyTorch Dataset for fake news detection."""
    
    def __init__(self, encodings: Dict[str, torch.Tensor]):
        """
        Initialize dataset.
        
        Args:
            encodings: Dictionary with input_ids, attention_mask, labels
        """
        self.encodings = encodings
    
    def __len__(self) -> int:
        return len(self.encodings["labels"])
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels": self.encodings["labels"][idx]
        }


def main():
    """Example usage of DataPreprocessor."""
    import yaml
    
    # Load config
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Initialize preprocessor
    preprocessor = DataPreprocessor(
        tokenizer_name=config["model"]["name"],
        max_length=config["data"]["max_length"],
        cache_dir=config["data"].get("cache_dir")
    )
    
    # Load and preprocess data
    preprocessor.load_dataset(
        config["data"]["dataset_name"],
        config["data"]["raw_dir"]
    )
    preprocessor.preprocess_data()
    
    # Create splits
    preprocessor.create_splits(
        test_size=config["data"]["test_split"],
        val_size=config["data"]["val_split"],
        random_state=config["training"]["seed"]
    )
    
    # Save processed data
    preprocessor.save_processed_data(config["data"]["processed_dir"])
    
    print("\nData preprocessing complete!")


if __name__ == "__main__":
    main()
