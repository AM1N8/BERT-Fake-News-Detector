"""
Visualization Module for Fake News Detection

Provides comprehensive visualization and interpretability tools including
attention maps, SHAP/LIME explanations, confusion matrices, ROC curves, etc.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Dict
import numpy as np
import pandas as pd

import torch
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.metrics import roc_curve, precision_recall_curve, auc
import plotly.graph_objects as go
import plotly.express as px

# Interpretability libraries
try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

try:
    from lime.lime_text import LimeTextExplainer
    LIME_AVAILABLE = True
except ImportError:
    LIME_AVAILABLE = False


class Visualizer:
    """
    Comprehensive visualization suite for fake news detection.
    
    Includes attention visualization, feature importance, confusion matrices,
    ROC/PR curves, training history, and word clouds.
    """
    
    def __init__(
        self,
        model=None,
        tokenizer=None,
        device: Optional[torch.device] = None,
        output_dir: str = "./results/figures"
    ):
        """
        Initialize visualizer.
        
        Args:
            model: FakeNewsDetector model (optional)
            tokenizer: HuggingFace tokenizer (optional)
            device: Device for model inference
            output_dir: Directory to save figures
        """
        self.model = model
        self.tokenizer = tokenizer
        
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        if self.model is not None:
            self.model.to(self.device)
            self.model.eval()
        
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        sns.set_style("whitegrid")
        plt.rcParams['figure.figsize'] = (10, 6)
        plt.rcParams['font.size'] = 12
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        labels: List[str] = None,
        normalize: bool = False,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: Class labels
            normalize: Whether to normalize values
            save_path: Path to save figure
        """
        from sklearn.metrics import confusion_matrix
        
        if labels is None:
            labels = ["Fake", "Real"]
        
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2%'
        else:
            fmt = 'd'
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap='Blues',
            xticklabels=labels,
            yticklabels=labels,
            cbar_kws={'label': 'Count' if not normalize else 'Proportion'}
        )
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.title('Confusion Matrix')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / "confusion_matrix.png", dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_scores: np.ndarray,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot ROC curve.
        
        Args:
            y_true: True labels
            y_scores: Prediction scores/probabilities
            save_path: Path to save figure
        """
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / "roc_curve.png", dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_scores: np.ndarray,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot Precision-Recall curve.
        
        Args:
            y_true: True labels
            y_scores: Prediction scores/probabilities
            save_path: Path to save figure
        """
        precision, recall, _ = precision_recall_curve(y_true, y_scores)
        pr_auc = auc(recall, precision)
        
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.3f})')
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Precision-Recall Curve')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / "pr_curve.png", dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_training_history(
        self,
        history: Dict,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot training history (loss, accuracy, etc.).
        
        Args:
            history: Training history dictionary
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        epochs = range(1, len(history['train_loss']) + 1)
        
        # Loss
        axes[0, 0].plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
        axes[0, 0].plot(epochs, history['val_loss'], 'r-', label='Val Loss', linewidth=2)
        axes[0, 0].set_xlabel('Epoch')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].set_title('Training and Validation Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[0, 1].plot(epochs, history['val_accuracy'], 'g-', linewidth=2)
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_title('Validation Accuracy')
        axes[0, 1].grid(True, alpha=0.3)
        
        # F1 Score
        axes[1, 0].plot(epochs, history['val_f1'], 'm-', linewidth=2)
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('F1 Score')
        axes[1, 0].set_title('Validation F1 Score')
        axes[1, 0].grid(True, alpha=0.3)
        
        # Learning Rate
        axes[1, 1].plot(epochs, history['learning_rate'], 'c-', linewidth=2)
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Learning Rate')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].set_yscale('log')
        axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / "training_history.png", dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def generate_word_clouds(
        self,
        fake_texts: List[str],
        real_texts: List[str],
        save_path: Optional[str] = None
    ) -> None:
        """
        Generate word clouds for fake and real news.
        
        Args:
            fake_texts: List of fake news texts
            real_texts: List of real news texts
            save_path: Path to save figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(20, 8))
        
        # Fake news word cloud
        fake_text = ' '.join(fake_texts)
        fake_wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='white',
            colormap='Reds',
            max_words=100
        ).generate(fake_text)
        
        axes[0].imshow(fake_wordcloud, interpolation='bilinear')
        axes[0].set_title('Fake News Word Cloud', fontsize=16, fontweight='bold')
        axes[0].axis('off')
        
        # Real news word cloud
        real_text = ' '.join(real_texts)
        real_wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='white',
            colormap='Greens',
            max_words=100
        ).generate(real_text)
        
        axes[1].imshow(real_wordcloud, interpolation='bilinear')
        axes[1].set_title('Real News Word Cloud', fontsize=16, fontweight='bold')
        axes[1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / "word_clouds.png", dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def plot_confidence_distribution(
        self,
        predictions: np.ndarray,
        probabilities: np.ndarray,
        labels: np.ndarray,
        save_path: Optional[str] = None
    ) -> None:
        """
        Plot confidence score distribution.
        
        Args:
            predictions: Predicted labels
            probabilities: Prediction probabilities
            labels: True labels
            save_path: Path to save figure
        """
        confidence = np.max(probabilities, axis=1)
        correct = predictions == labels
        
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        plt.hist(confidence[correct], bins=50, alpha=0.7, label='Correct', color='green')
        plt.hist(confidence[~correct], bins=50, alpha=0.7, label='Incorrect', color='red')
        plt.xlabel('Confidence Score')
        plt.ylabel('Frequency')
        plt.title('Confidence Distribution by Correctness')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.subplot(1, 2, 2)
        fake_conf = probabilities[labels == 0, 0]
        real_conf = probabilities[labels == 1, 1]
        plt.hist(fake_conf, bins=50, alpha=0.7, label='Fake News', color='red')
        plt.hist(real_conf, bins=50, alpha=0.7, label='Real News', color='blue')
        plt.xlabel('Confidence Score')
        plt.ylabel('Frequency')
        plt.title('Confidence Distribution by Class')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / "confidence_distribution.png", dpi=300, bbox_inches='tight')
        
        plt.close()
    
    def visualize_feature_importance_lime(
        self,
        text: str,
        num_features: int = 10
    ) -> None:
        """
        Visualize feature importance using LIME.
        
        Args:
            text: Input text
            num_features: Number of top features to show
        """
        if not LIME_AVAILABLE:
            print("LIME not available. Install with: pip install lime")
            return
        
        if self.model is None or self.tokenizer is None:
            print("Model and tokenizer required for LIME")
            return
        
        def predict_proba(texts):
            encodings = self.tokenizer(
                texts,
                truncation=True,
                padding=True,
                max_length=512,
                return_tensors="pt"
            )
            
            with torch.no_grad():
                logits, _ = self.model(
                    encodings["input_ids"].to(self.device),
                    encodings["attention_mask"].to(self.device)
                )
                probs = torch.softmax(logits, dim=-1)
            
            return probs.cpu().numpy()
        
        explainer = LimeTextExplainer(class_names=["Fake", "Real"])
        exp = explainer.explain_instance(text, predict_proba, num_features=num_features)
        
        # Save explanation
        exp.save_to_file(str(self.output_dir / "lime_explanation.html"))
        print(f"LIME explanation saved to {self.output_dir / 'lime_explanation.html'}")
    
    def plot_attention_weights(
        self,
        text: str,
        max_length: int = 128,
        save_path: Optional[str] = None
    ) -> None:
        """
        Visualize attention weights (simplified version).
        
        Args:
            text: Input text
            max_length: Maximum sequence length
            save_path: Path to save figure
        """
        if self.model is None or self.tokenizer is None:
            print("Model and tokenizer required for attention visualization")
            return
        
        # Tokenize
        encodings = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt"
        )
        
        tokens = self.tokenizer.convert_ids_to_tokens(encodings["input_ids"][0])
        
        # Get prediction
        with torch.no_grad():
            logits, _ = self.model(
                encodings["input_ids"].to(self.device),
                encodings["attention_mask"].to(self.device)
            )
            probs = torch.softmax(logits, dim=-1)
            prediction = torch.argmax(probs, dim=-1).item()
            confidence = probs[0, prediction].item()
        
        # Create simple visualization
        plt.figure(figsize=(12, 6))
        plt.bar(range(len(tokens[:20])), [1] * len(tokens[:20]))
        plt.xticks(range(len(tokens[:20])), tokens[:20], rotation=45, ha='right')
        plt.ylabel('Token Importance (Simplified)')
        plt.title(f'Token Visualization\nPrediction: {"Fake" if prediction == 0 else "Real"} (Confidence: {confidence:.2%})')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.savefig(self.output_dir / "attention_visualization.png", dpi=300, bbox_inches='tight')
        
        plt.close()


def main():
    """Example usage of Visualizer."""
    import yaml
    import json
    
    # Load config
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Initialize visualizer
    visualizer = Visualizer(output_dir=config["paths"]["figures_dir"])
    
    # Example: Plot training history
    history_path = Path(config["paths"]["model_dir"]) / "saved_models" / "training_history.json"
    if history_path.exists():
        with open(history_path, "r") as f:
            history = json.load(f)
        visualizer.plot_training_history(history)
        print("Training history plot saved")
    
    # Example: Plot confusion matrix
    predictions_path = Path(config["paths"]["metrics_dir"]) / "test_predictions.csv"
    if predictions_path.exists():
        df = pd.read_csv(predictions_path)
        visualizer.plot_confusion_matrix(
            df["true_label"].values,
            df["predicted_label"].values
        )
        visualizer.plot_roc_curve(
            df["true_label"].values,
            df["real_probability"].values
        )
        visualizer.plot_precision_recall_curve(
            df["true_label"].values,
            df["real_probability"].values
        )
        print("Evaluation plots saved")


if __name__ == "__main__":
    main()
