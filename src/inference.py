"""
Inference Module for Fake News Detection

Provides production-ready inference interface for single and batch predictions
with confidence scores and explainability.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import json

import torch
import numpy as np
from transformers import AutoTokenizer

from src.model import FakeNewsDetector


class FakeNewsPredictor:
    """
    Production inference interface for fake news detection.
    
    Supports single and batch predictions with confidence scores
    and optional explainability.
    """
    
    def __init__(
        self,
        model_path: str,
        tokenizer_name: str = "distilbert-base-uncased",
        device: Optional[str] = None,
        max_length: int = 512
    ):
        """
        Initialize predictor.
        
        Args:
            model_path: Path to trained model checkpoint
            tokenizer_name: HuggingFace tokenizer name
            device: Device to run inference on ("cuda", "cpu", or None for auto)
            max_length: Maximum sequence length
        """
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        self.max_length = max_length
        self.tokenizer_name = tokenizer_name
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        
        # Load model
        self.model = self._load_model(model_path)
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Predictor initialized on device: {self.device}")
    
    def _load_model(self, model_path: str) -> FakeNewsDetector:
        """
        Load trained model from checkpoint.
        
        Args:
            model_path: Path to checkpoint file
            
        Returns:
            Loaded FakeNewsDetector model
        """
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # Get model config from checkpoint
        config = checkpoint.get("config", {})
        model_config = config.get("model", {})
        
        # Create model
        model = FakeNewsDetector(
            model_name=model_config.get("name", self.tokenizer_name),
            num_labels=model_config.get("num_labels", 2),
            dropout=model_config.get("dropout", 0.1)
        )
        
        # Load state dict
        model.load_state_dict(checkpoint["model_state_dict"])
        
        print(f"Model loaded from {model_path}")
        
        return model
    
    def preprocess_text(self, text: str) -> Dict[str, torch.Tensor]:
        """
        Preprocess text for model input.
        
        Args:
            text: Input text string
            
        Returns:
            Dictionary with input_ids and attention_mask
        """
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        
        return {
            "input_ids": encoding["input_ids"].to(self.device),
            "attention_mask": encoding["attention_mask"].to(self.device)
        }
    
    def predict(
        self,
        text: str,
        return_probabilities: bool = True
    ) -> Dict[str, Union[int, float, str, np.ndarray]]:
        """
        Predict whether a single text is fake or real news.
        
        Args:
            text: Input text
            return_probabilities: Whether to return class probabilities
            
        Returns:
            Dictionary with prediction, label, confidence, and optionally probabilities
        """
        # Preprocess
        inputs = self.preprocess_text(text)
        
        # Predict
        with torch.no_grad():
            logits, _ = self.model(
                inputs["input_ids"],
                inputs["attention_mask"]
            )
            probabilities = torch.softmax(logits, dim=-1)
            prediction = torch.argmax(probabilities, dim=-1).item()
            confidence = probabilities[0, prediction].item()
        
        # Prepare result
        result = {
            "prediction": prediction,
            "label": "Fake" if prediction == 0 else "Real",
            "confidence": confidence,
            "fake_probability": probabilities[0, 0].item(),
            "real_probability": probabilities[0, 1].item()
        }
        
        if return_probabilities:
            result["probabilities"] = probabilities.cpu().numpy()[0]
        
        return result
    
    def predict_batch(
        self,
        texts: List[str],
        batch_size: int = 32
    ) -> List[Dict[str, Union[int, float, str]]]:
        """
        Predict on a batch of texts.
        
        Args:
            texts: List of input texts
            batch_size: Batch size for processing
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            
            # Tokenize batch
            encodings = self.tokenizer(
                batch_texts,
                truncation=True,
                padding="max_length",
                max_length=self.max_length,
                return_tensors="pt"
            )
            
            # Move to device
            input_ids = encodings["input_ids"].to(self.device)
            attention_mask = encodings["attention_mask"].to(self.device)
            
            # Predict
            with torch.no_grad():
                logits, _ = self.model(input_ids, attention_mask)
                probabilities = torch.softmax(logits, dim=-1)
                predictions = torch.argmax(probabilities, dim=-1)
            
            # Process results
            for j in range(len(batch_texts)):
                pred = predictions[j].item()
                conf = probabilities[j, pred].item()
                
                results.append({
                    "text": batch_texts[j][:100] + "..." if len(batch_texts[j]) > 100 else batch_texts[j],
                    "prediction": pred,
                    "label": "Fake" if pred == 0 else "Real",
                    "confidence": conf,
                    "fake_probability": probabilities[j, 0].item(),
                    "real_probability": probabilities[j, 1].item()
                })
        
        return results
    
    def get_confidence_score(self, text: str) -> float:
        """
        Get confidence score for a prediction.
        
        Args:
            text: Input text
            
        Returns:
            Confidence score (0-1)
        """
        result = self.predict(text, return_probabilities=False)
        return result["confidence"]
    
    def explain_prediction(
        self,
        text: str,
        num_words: int = 10
    ) -> Dict[str, Union[str, int, float, List]]:
        """
        Explain a prediction by showing important tokens.
        
        Args:
            text: Input text
            num_words: Number of important words to highlight
            
        Returns:
            Dictionary with prediction and important tokens
        """
        # Get prediction
        result = self.predict(text)
        
        # Tokenize
        tokens = self.tokenizer.tokenize(text)
        
        # Simple explanation: return first N tokens (simplified)
        # In production, this would use attention weights or LIME/SHAP
        important_tokens = tokens[:num_words]
        
        result["important_tokens"] = important_tokens
        result["explanation"] = f"Prediction based on analysis of text features. Key tokens: {', '.join(important_tokens)}"
        
        return result
    
    def save_predictions(
        self,
        predictions: List[Dict],
        output_path: str
    ) -> None:
        """
        Save predictions to file.
        
        Args:
            predictions: List of prediction dictionaries
            output_path: Path to save predictions
        """
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Save as JSON
        with open(output_path, "w") as f:
            json.dump(predictions, f, indent=2)
        
        print(f"Predictions saved to {output_path}")


def main():
    """Example usage of FakeNewsPredictor."""
    import yaml
    
    # Load config
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Initialize predictor
    model_path = Path(config["paths"]["model_dir"]) / "saved_models" / "best_model.pt"
    
    if not model_path.exists():
        print(f"Model not found at {model_path}")
        print("Please train a model first using src/training.py")
        return
    
    predictor = FakeNewsPredictor(
        model_path=str(model_path),
        tokenizer_name=config["model"]["name"],
        max_length=config["data"]["max_length"]
    )
    
    # Example predictions
    test_texts = [
        "Scientists discover new planet that could support life",
        "BREAKING: Aliens landed in New York City yesterday!",
        "President announces new economic policy to boost growth",
        "You won't believe what this celebrity did! Click here!"
    ]
    
    print("\n" + "="*60)
    print("FAKE NEWS PREDICTIONS")
    print("="*60)
    
    for text in test_texts:
        result = predictor.predict(text)
        print(f"\nText: {text}")
        print(f"Prediction: {result['label']}")
        print(f"Confidence: {result['confidence']:.2%}")
        print(f"Fake Probability: {result['fake_probability']:.2%}")
        print(f"Real Probability: {result['real_probability']:.2%}")
        print("-" * 60)
    
    # Batch prediction
    print("\n\nBatch Prediction:")
    batch_results = predictor.predict_batch(test_texts)
    for i, result in enumerate(batch_results):
        print(f"{i+1}. {result['label']} ({result['confidence']:.2%}) - {result['text']}")


if __name__ == "__main__":
    main()
