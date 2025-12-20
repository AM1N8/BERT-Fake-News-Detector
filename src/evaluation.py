"""
Evaluation Module for Fake News Detection

Comprehensive evaluation framework with multiple metrics, error analysis,
and comparison utilities.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)
from tqdm import tqdm

from src.model import FakeNewsDetector


class Evaluator:
    """
    Comprehensive evaluator for fake news detection models.
    
    Computes multiple metrics, generates confusion matrices, performs error
    analysis, and compares with baselines.
    """
    
    def __init__(
        self,
        model: FakeNewsDetector,
        test_loader: DataLoader,
        device: Optional[torch.device] = None
    ):
        """
        Initialize evaluator.
        
        Args:
            model: FakeNewsDetector model
            test_loader: Test data loader
            device: Device to evaluate on (auto-detected if None)
        """
        self.model = model
        self.test_loader = test_loader
        
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        self.model.to(self.device)
        self.model.eval()
        
        self.predictions = None
        self.labels = None
        self.probabilities = None
        self.logits = None
    
    def predict(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate predictions on test set.
        
        Returns:
            Tuple of (predictions, labels, probabilities)
        """
        all_predictions = []
        all_labels = []
        all_probabilities = []
        all_logits = []
        
        with torch.no_grad():
            for batch in tqdm(self.test_loader, desc="Evaluating"):
                # Move batch to device
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                # Forward pass
                logits, _ = self.model(input_ids, attention_mask)
                
                # Get predictions and probabilities
                probabilities = torch.softmax(logits, dim=-1)
                predictions = torch.argmax(logits, dim=-1)
                
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                all_probabilities.extend(probabilities.cpu().numpy())
                all_logits.extend(logits.cpu().numpy())
        
        self.predictions = np.array(all_predictions)
        self.labels = np.array(all_labels)
        self.probabilities = np.array(all_probabilities)
        self.logits = np.array(all_logits)
        
        return self.predictions, self.labels, self.probabilities
    
    def compute_metrics(self) -> Dict[str, float]:
        """
        Compute comprehensive evaluation metrics.
        
        Returns:
            Dictionary of metric names and values
        """
        if self.predictions is None:
            self.predict()
        
        # Basic metrics
        accuracy = accuracy_score(self.labels, self.predictions)
        
        # Per-class metrics
        precision_macro = precision_score(self.labels, self.predictions, average='macro')
        recall_macro = recall_score(self.labels, self.predictions, average='macro')
        f1_macro = f1_score(self.labels, self.predictions, average='macro')
        
        precision_weighted = precision_score(self.labels, self.predictions, average='weighted')
        recall_weighted = recall_score(self.labels, self.predictions, average='weighted')
        f1_weighted = f1_score(self.labels, self.predictions, average='weighted')
        
        # Binary metrics (for fake class)
        precision_binary = precision_score(self.labels, self.predictions, pos_label=0)
        recall_binary = recall_score(self.labels, self.predictions, pos_label=0)
        f1_binary = f1_score(self.labels, self.predictions, pos_label=0)
        
        # ROC-AUC and PR-AUC
        try:
            roc_auc = roc_auc_score(self.labels, self.probabilities[:, 1])
            pr_auc = average_precision_score(self.labels, self.probabilities[:, 1])
        except:
            roc_auc = 0.0
            pr_auc = 0.0
        
        metrics = {
            "accuracy": accuracy,
            "precision_macro": precision_macro,
            "recall_macro": recall_macro,
            "f1_macro": f1_macro,
            "precision_weighted": precision_weighted,
            "recall_weighted": recall_weighted,
            "f1_weighted": f1_weighted,
            "precision_fake": precision_binary,
            "recall_fake": recall_binary,
            "f1_fake": f1_binary,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc
        }
        
        return metrics
    
    def generate_confusion_matrix(self) -> np.ndarray:
        """
        Generate confusion matrix.
        
        Returns:
            Confusion matrix as numpy array
        """
        if self.predictions is None:
            self.predict()
        
        cm = confusion_matrix(self.labels, self.predictions)
        return cm
    
    def get_classification_report(self) -> str:
        """
        Generate detailed classification report.
        
        Returns:
            Classification report as string
        """
        if self.predictions is None:
            self.predict()
        
        target_names = ["Fake", "Real"]
        report = classification_report(
            self.labels,
            self.predictions,
            target_names=target_names,
            digits=4
        )
        
        return report
    
    def analyze_errors(self, texts: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Perform error analysis on misclassified samples.
        
        Args:
            texts: Optional list of original texts
            
        Returns:
            DataFrame with error analysis
        """
        if self.predictions is None:
            self.predict()
        
        # Find misclassified samples
        errors = self.predictions != self.labels
        error_indices = np.where(errors)[0]
        
        error_data = {
            "index": error_indices,
            "true_label": self.labels[errors],
            "predicted_label": self.predictions[errors],
            "confidence": np.max(self.probabilities[errors], axis=1),
            "fake_probability": self.probabilities[errors, 0],
            "real_probability": self.probabilities[errors, 1]
        }
        
        if texts is not None:
            error_data["text"] = [texts[i] for i in error_indices]
        
        error_df = pd.DataFrame(error_data)
        
        # Add error type
        error_df["error_type"] = error_df.apply(
            lambda row: "False Positive" if row["predicted_label"] == 0 else "False Negative",
            axis=1
        )
        
        return error_df
    
    def get_per_class_performance(self) -> Dict[str, Dict[str, float]]:
        """
        Get detailed performance metrics per class.
        
        Returns:
            Dictionary with per-class metrics
        """
        if self.predictions is None:
            self.predict()
        
        cm = self.generate_confusion_matrix()
        
        # For binary classification
        tn, fp, fn, tp = cm.ravel()
        
        fake_metrics = {
            "precision": tp / (tp + fp) if (tp + fp) > 0 else 0,
            "recall": tp / (tp + fn) if (tp + fn) > 0 else 0,
            "f1": f1_score(self.labels, self.predictions, pos_label=0),
            "support": tp + fn
        }
        
        real_metrics = {
            "precision": tn / (tn + fn) if (tn + fn) > 0 else 0,
            "recall": tn / (tn + fp) if (tn + fp) > 0 else 0,
            "f1": f1_score(self.labels, self.predictions, pos_label=1),
            "support": tn + fp
        }
        
        return {
            "fake": fake_metrics,
            "real": real_metrics
        }
    
    def compare_with_baseline(
        self,
        baseline_predictions: np.ndarray,
        baseline_name: str = "Baseline"
    ) -> pd.DataFrame:
        """
        Compare model performance with baseline.
        
        Args:
            baseline_predictions: Baseline model predictions
            baseline_name: Name of baseline model
            
        Returns:
            DataFrame comparing metrics
        """
        if self.predictions is None:
            self.predict()
        
        # Compute metrics for both models
        model_metrics = self.compute_metrics()
        
        baseline_metrics = {
            "accuracy": accuracy_score(self.labels, baseline_predictions),
            "precision_macro": precision_score(self.labels, baseline_predictions, average='macro'),
            "recall_macro": recall_score(self.labels, baseline_predictions, average='macro'),
            "f1_macro": f1_score(self.labels, baseline_predictions, average='macro'),
        }
        
        # Create comparison DataFrame
        comparison = pd.DataFrame({
            "Metric": list(baseline_metrics.keys()),
            baseline_name: list(baseline_metrics.values()),
            "Our Model": [model_metrics[k] for k in baseline_metrics.keys()],
        })
        
        comparison["Improvement"] = comparison["Our Model"] - comparison[baseline_name]
        comparison["Improvement %"] = (comparison["Improvement"] / comparison[baseline_name]) * 100
        
        return comparison
    
    def save_results(self, output_dir: str, prefix: str = "test") -> None:
        """
        Save evaluation results to disk.
        
        Args:
            output_dir: Directory to save results
            prefix: Prefix for output files
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        if self.predictions is None:
            self.predict()
        
        # Save metrics
        metrics = self.compute_metrics()
        metrics_path = output_path / f"{prefix}_metrics.json"
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        
        # Save classification report
        report = self.get_classification_report()
        report_path = output_path / f"{prefix}_classification_report.txt"
        with open(report_path, "w") as f:
            f.write(report)
        
        # Save confusion matrix
        cm = self.generate_confusion_matrix()
        cm_path = output_path / f"{prefix}_confusion_matrix.npy"
        np.save(cm_path, cm)
        
        # Save predictions
        predictions_df = pd.DataFrame({
            "true_label": self.labels,
            "predicted_label": self.predictions,
            "fake_probability": self.probabilities[:, 0],
            "real_probability": self.probabilities[:, 1],
            "confidence": np.max(self.probabilities, axis=1)
        })
        predictions_path = output_path / f"{prefix}_predictions.csv"
        predictions_df.to_csv(predictions_path, index=False)
        
        print(f"\nResults saved to {output_path}")
        print(f"- Metrics: {metrics_path}")
        print(f"- Classification Report: {report_path}")
        print(f"- Confusion Matrix: {cm_path}")
        print(f"- Predictions: {predictions_path}")
    
    def print_summary(self) -> None:
        """Print evaluation summary."""
        if self.predictions is None:
            self.predict()
        
        metrics = self.compute_metrics()
        cm = self.generate_confusion_matrix()
        
        print("\n" + "="*60)
        print("EVALUATION SUMMARY")
        print("="*60)
        
        print(f"\nOverall Metrics:")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")
        print(f"  F1 Score (Macro): {metrics['f1_macro']:.4f}")
        print(f"  F1 Score (Weighted): {metrics['f1_weighted']:.4f}")
        print(f"  ROC-AUC: {metrics['roc_auc']:.4f}")
        print(f"  PR-AUC: {metrics['pr_auc']:.4f}")
        
        print(f"\nFake News Detection:")
        print(f"  Precision: {metrics['precision_fake']:.4f}")
        print(f"  Recall: {metrics['recall_fake']:.4f}")
        print(f"  F1 Score: {metrics['f1_fake']:.4f}")
        
        print(f"\nConfusion Matrix:")
        print(f"  TN: {cm[1,1]:4d}  FP: {cm[1,0]:4d}")
        print(f"  FN: {cm[0,1]:4d}  TP: {cm[0,0]:4d}")
        
        print("\n" + "="*60)


def main():
    """Example usage of Evaluator."""
    import yaml
    from src.data_preprocessing import DataPreprocessor, FakeNewsDataset
    from src.model import FakeNewsDetector
    
    # Load config
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Load processed data
    preprocessor = DataPreprocessor(
        tokenizer_name=config["model"]["name"],
        max_length=config["data"]["max_length"]
    )
    
    _, _, test_encodings = preprocessor.load_processed_data(
        config["data"]["processed_dir"]
    )
    
    # Create dataset
    test_dataset = FakeNewsDataset(test_encodings)
    
    # Create data loader
    test_loader = DataLoader(
        test_dataset,
        batch_size=config["evaluation"]["batch_size"],
        shuffle=False
    )
    
    # Load model
    model = FakeNewsDetector(
        model_name=config["model"]["name"],
        num_labels=config["model"]["num_labels"],
        dropout=config["model"]["dropout"]
    )
    
    # Load best checkpoint
    checkpoint_path = Path(config["paths"]["model_dir"]) / "saved_models" / "best_model.pt"
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint["model_state_dict"])
    
    # Create evaluator
    evaluator = Evaluator(model, test_loader)
    
    # Evaluate
    evaluator.predict()
    evaluator.print_summary()
    
    # Save results
    evaluator.save_results(config["paths"]["metrics_dir"])


if __name__ == "__main__":
    main()
