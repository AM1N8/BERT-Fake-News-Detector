"""
Model Architecture Module for Fake News Detection

Implements BERT/DistilBERT-based models for binary classification.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
from transformers import (
    AutoModel,
    AutoConfig,
    PreTrainedModel
)


class FakeNewsDetector(nn.Module):
    """
    BERT/DistilBERT-based fake news detector.
    
    Uses a pre-trained transformer model with a custom classification head
    for binary fake news detection.
    """
    
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = 2,
        dropout: float = 0.1,
        hidden_size: Optional[int] = None,
        freeze_base: bool = False,
        freeze_layers: int = 0
    ):
        """
        Initialize the fake news detector model.
        
        Args:
            model_name: HuggingFace model name
            num_labels: Number of output classes (2 for binary)
            dropout: Dropout probability
            hidden_size: Hidden size for classification head (auto-detected if None)
            freeze_base: Whether to freeze the entire base model
            freeze_layers: Number of base layers to freeze (0 = none)
        """
        super(FakeNewsDetector, self).__init__()
        
        self.model_name = model_name
        self.num_labels = num_labels
        
        # Load pre-trained transformer
        self.config = AutoConfig.from_pretrained(model_name)
        self.transformer = AutoModel.from_pretrained(model_name)
        
        # Get hidden size from config
        if hidden_size is None:
            hidden_size = self.config.hidden_size
        
        self.hidden_size = hidden_size
        
        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)
        
        # Optionally freeze layers
        if freeze_base:
            self._freeze_base_model()
        elif freeze_layers > 0:
            self.freeze_base_layers(freeze_layers)
    
    def _freeze_base_model(self) -> None:
        """Freeze all parameters in the base transformer model."""
        for param in self.transformer.parameters():
            param.requires_grad = False
        print("Froze all base model parameters")
    
    def freeze_base_layers(self, num_layers: int) -> None:
        """
        Freeze the first N layers of the transformer.
        
        Args:
            num_layers: Number of layers to freeze
        """
        # Different models have different layer structures
        if hasattr(self.transformer, 'encoder'):
            # BERT-style models
            layers = self.transformer.encoder.layer
        elif hasattr(self.transformer, 'transformer'):
            # DistilBERT
            layers = self.transformer.transformer.layer
        else:
            print("Warning: Could not identify layer structure for freezing")
            return
        
        num_layers = min(num_layers, len(layers))
        
        for i in range(num_layers):
            for param in layers[i].parameters():
                param.requires_grad = False
        
        print(f"Froze {num_layers} base model layers")
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through the model.
        
        Args:
            input_ids: Token IDs [batch_size, seq_len]
            attention_mask: Attention mask [batch_size, seq_len]
            labels: Ground truth labels [batch_size] (optional)
            
        Returns:
            Tuple of (logits, loss) where loss is None if labels not provided
        """
        # Get transformer outputs
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask
        )
        
        # Get [CLS] token representation (first token)
        # For DistilBERT: outputs.last_hidden_state
        # For BERT: outputs.last_hidden_state or outputs.pooler_output
        if hasattr(outputs, 'pooler_output') and outputs.pooler_output is not None:
            pooled_output = outputs.pooler_output
        else:
            # Use [CLS] token (first token)
            pooled_output = outputs.last_hidden_state[:, 0, :]
        
        # Apply dropout and classification head
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        
        # Calculate loss if labels provided
        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits, labels)
        
        return logits, loss
    
    def get_model_summary(self) -> dict:
        """
        Get model summary statistics.
        
        Returns:
            Dictionary with model information
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        frozen_params = total_params - trainable_params
        
        return {
            "model_name": self.model_name,
            "num_labels": self.num_labels,
            "hidden_size": self.hidden_size,
            "total_parameters": total_params,
            "trainable_parameters": trainable_params,
            "frozen_parameters": frozen_params,
            "trainable_percentage": 100 * trainable_params / total_params if total_params > 0 else 0
        }
    
    def print_summary(self) -> None:
        """Print model summary."""
        summary = self.get_model_summary()
        print("\n" + "="*50)
        print("Model Summary")
        print("="*50)
        print(f"Model Name: {summary['model_name']}")
        print(f"Number of Labels: {summary['num_labels']}")
        print(f"Hidden Size: {summary['hidden_size']}")
        print(f"Total Parameters: {summary['total_parameters']:,}")
        print(f"Trainable Parameters: {summary['trainable_parameters']:,}")
        print(f"Frozen Parameters: {summary['frozen_parameters']:,}")
        print(f"Trainable: {summary['trainable_percentage']:.2f}%")
        print("="*50 + "\n")


class EnsembleFakeNewsDetector(nn.Module):
    """
    Ensemble of multiple fake news detectors.
    
    Combines predictions from multiple models for improved robustness.
    """
    
    def __init__(self, models: list):
        """
        Initialize ensemble.
        
        Args:
            models: List of FakeNewsDetector models
        """
        super(EnsembleFakeNewsDetector, self).__init__()
        self.models = nn.ModuleList(models)
        self.num_models = len(models)
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass through ensemble.
        
        Args:
            input_ids: Token IDs
            attention_mask: Attention mask
            labels: Ground truth labels (optional)
            
        Returns:
            Tuple of (averaged logits, averaged loss)
        """
        all_logits = []
        all_losses = []
        
        for model in self.models:
            logits, loss = model(input_ids, attention_mask, labels)
            all_logits.append(logits)
            if loss is not None:
                all_losses.append(loss)
        
        # Average logits
        avg_logits = torch.stack(all_logits).mean(dim=0)
        
        # Average losses
        avg_loss = None
        if all_losses:
            avg_loss = torch.stack(all_losses).mean()
        
        return avg_logits, avg_loss


def create_model(config: dict) -> FakeNewsDetector:
    """
    Create a fake news detector model from configuration.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        Initialized FakeNewsDetector model
    """
    model = FakeNewsDetector(
        model_name=config["model"]["name"],
        num_labels=int(config["model"]["num_labels"]),
        dropout=float(config["model"]["dropout"]),
        freeze_layers=int(config["model"].get("freeze_layers", 0))
    )
    
    model.print_summary()
    
    return model


def main():
    """Example usage of FakeNewsDetector."""
    import yaml
    
    # Load config
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Create model
    model = create_model(config)
    
    # Test forward pass
    batch_size = 4
    seq_len = 128
    
    dummy_input_ids = torch.randint(0, 30522, (batch_size, seq_len))
    dummy_attention_mask = torch.ones(batch_size, seq_len)
    dummy_labels = torch.randint(0, 2, (batch_size,))
    
    logits, loss = model(dummy_input_ids, dummy_attention_mask, dummy_labels)
    
    print(f"Input shape: {dummy_input_ids.shape}")
    print(f"Logits shape: {logits.shape}")
    print(f"Loss: {loss.item():.4f}")
    
    # Test predictions
    with torch.no_grad():
        predictions = torch.argmax(logits, dim=-1)
        print(f"Predictions: {predictions}")
        print(f"Labels: {dummy_labels}")


if __name__ == "__main__":
    main()
