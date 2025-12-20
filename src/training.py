"""
Training Module for Fake News Detection

Implements comprehensive training pipeline with early stopping, checkpointing,
learning rate scheduling, and logging.
"""

import os
import json
from pathlib import Path
from typing import Dict, Optional, Tuple
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
import numpy as np

from src.model import FakeNewsDetector
from src.data_preprocessing import FakeNewsDataset


class Trainer:
    """
    Comprehensive trainer for fake news detection models.
    
    Includes training loop, validation, early stopping, checkpointing,
    and TensorBoard logging.
    """
    
    def __init__(
        self,
        model: FakeNewsDetector,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: dict,
        device: Optional[torch.device] = None
    ):
        """
        Initialize trainer.
        
        Args:
            model: FakeNewsDetector model
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Configuration dictionary
            device: Device to train on (auto-detected if None)
        """
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        
        # Set device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        self.model.to(self.device)
        
        # Training config
        self.num_epochs = int(config["training"]["num_epochs"])
        self.learning_rate = float(config["training"]["learning_rate"])
        self.weight_decay = float(config["training"]["weight_decay"])
        self.warmup_steps = int(config["training"]["warmup_steps"])
        self.gradient_clip = float(config["training"]["gradient_clip"])
        self.early_stopping_patience = int(config["training"]["early_stopping_patience"])
        self.save_steps = int(config["training"]["save_steps"])
        self.logging_steps = int(config["training"]["logging_steps"])
        
        # Setup optimizer
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay
        )
        
        # Setup learning rate scheduler
        total_steps = len(train_loader) * self.num_epochs
        self.scheduler = get_linear_schedule_with_warmup(
            self.optimizer,
            num_warmup_steps=self.warmup_steps,
            num_training_steps=total_steps
        )
        
        # Setup logging
        log_dir = Path(config["paths"]["logs_dir"]) / time.strftime("%Y%m%d-%H%M%S")
        self.writer = SummaryWriter(log_dir=log_dir)
        
        # Tracking variables
        self.global_step = 0
        self.best_val_loss = float('inf')
        self.best_val_f1 = 0.0
        self.patience_counter = 0
        self.training_history = {
            "train_loss": [],
            "val_loss": [],
            "val_accuracy": [],
            "val_f1": [],
            "learning_rate": []
        }
        
        # Paths
        self.model_dir = Path(config["paths"]["model_dir"]) / "saved_models"
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Training on device: {self.device}")
        print(f"Total training steps: {total_steps}")
    
    def train_epoch(self) -> float:
        """
        Train for one epoch.
        
        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for batch in progress_bar:
            # Move batch to device
            input_ids = batch["input_ids"].to(self.device)
            attention_mask = batch["attention_mask"].to(self.device)
            labels = batch["labels"].to(self.device)
            
            # Forward pass
            logits, loss = self.model(input_ids, attention_mask, labels)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping
            if self.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.gradient_clip
                )
            
            # Update weights
            self.optimizer.step()
            self.scheduler.step()
            
            # Track loss
            total_loss += loss.item()
            self.global_step += 1
            
            # Log to tensorboard
            if self.global_step % self.config["training"]["logging_steps"] == 0:
                self.writer.add_scalar(
                    "train/loss",
                    loss.item(),
                    self.global_step
                )
                self.writer.add_scalar(
                    "train/learning_rate",
                    self.scheduler.get_last_lr()[0],
                    self.global_step
                )
            
            # Update progress bar
            progress_bar.set_postfix({"loss": f"{loss.item():.4f}"})
        
        avg_loss = total_loss / len(self.train_loader)
        return avg_loss
    
    def validate(self) -> Tuple[float, float, float]:
        """
        Validate the model.
        
        Returns:
            Tuple of (loss, accuracy, f1_score)
        """
        self.model.eval()
        total_loss = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in tqdm(self.val_loader, desc="Validation"):
                # Move batch to device
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)
                
                # Forward pass
                logits, loss = self.model(input_ids, attention_mask, labels)
                
                # Track loss
                total_loss += loss.item()
                
                # Get predictions
                predictions = torch.argmax(logits, dim=-1)
                all_predictions.extend(predictions.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        # Calculate metrics
        avg_loss = total_loss / len(self.val_loader)
        
        all_predictions = np.array(all_predictions)
        all_labels = np.array(all_labels)
        
        accuracy = (all_predictions == all_labels).mean()
        
        # Calculate F1 score
        from sklearn.metrics import f1_score
        f1 = f1_score(all_labels, all_predictions, average='binary')
        
        return avg_loss, accuracy, f1
    
    def save_checkpoint(
        self,
        epoch: int,
        is_best: bool = False,
        filename: Optional[str] = None
    ) -> None:
        """
        Save model checkpoint.
        
        Args:
            epoch: Current epoch number
            is_best: Whether this is the best model so far
            filename: Custom filename (auto-generated if None)
        """
        if filename is None:
            filename = f"checkpoint_epoch_{epoch}.pt"
        
        checkpoint = {
            "epoch": epoch,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "best_val_f1": self.best_val_f1,
            "training_history": self.training_history,
            "config": self.config
        }
        
        checkpoint_path = self.model_dir / filename
        torch.save(checkpoint, checkpoint_path)
        
        if is_best:
            best_path = self.model_dir / "best_model.pt"
            torch.save(checkpoint, best_path)
            print(f"Saved best model to {best_path}")
    
    def load_checkpoint(self, checkpoint_path: str) -> int:
        """
        Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            
        Returns:
            Epoch number from checkpoint
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.best_val_loss = checkpoint["best_val_loss"]
        self.best_val_f1 = checkpoint["best_val_f1"]
        self.training_history = checkpoint["training_history"]
        
        print(f"Loaded checkpoint from {checkpoint_path}")
        
        return checkpoint["epoch"]
    
    def train(self, resume_from: Optional[str] = None) -> Dict:
        """
        Main training loop.
        
        Args:
            resume_from: Path to checkpoint to resume from (optional)
            
        Returns:
            Training history dictionary
        """
        start_epoch = 0
        
        if resume_from:
            start_epoch = self.load_checkpoint(resume_from) + 1
        
        print(f"\nStarting training for {self.num_epochs} epochs...")
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        
        for epoch in range(start_epoch, self.num_epochs):
            print(f"\nEpoch {epoch + 1}/{self.num_epochs}")
            print("-" * 50)
            
            # Train
            train_loss = self.train_epoch()
            
            # Validate
            val_loss, val_accuracy, val_f1 = self.validate()
            
            # Get current learning rate
            current_lr = self.scheduler.get_last_lr()[0]
            
            # Update history
            self.training_history["train_loss"].append(train_loss)
            self.training_history["val_loss"].append(val_loss)
            self.training_history["val_accuracy"].append(val_accuracy)
            self.training_history["val_f1"].append(val_f1)
            self.training_history["learning_rate"].append(current_lr)
            
            # Log to tensorboard
            self.writer.add_scalar("epoch/train_loss", train_loss, epoch)
            self.writer.add_scalar("epoch/val_loss", val_loss, epoch)
            self.writer.add_scalar("epoch/val_accuracy", val_accuracy, epoch)
            self.writer.add_scalar("epoch/val_f1", val_f1, epoch)
            
            # Print metrics
            print(f"Train Loss: {train_loss:.4f}")
            print(f"Val Loss: {val_loss:.4f}")
            print(f"Val Accuracy: {val_accuracy:.4f}")
            print(f"Val F1: {val_f1:.4f}")
            print(f"Learning Rate: {current_lr:.2e}")
            
            # Save checkpoint periodically
            steps_per_epoch = len(self.train_loader)
            if self.save_steps > 0 and steps_per_epoch > 0:
                save_every_n_epochs = self.save_steps // steps_per_epoch
                if save_every_n_epochs > 0:
                    if (epoch + 1) % save_every_n_epochs == 0:
                        self.save_checkpoint(epoch)
                else:
                    # If save_steps < steps_per_epoch, we save every epoch
                    self.save_checkpoint(epoch)
            
            # Check for best model
            is_best = val_f1 > self.best_val_f1
            if is_best:
                self.best_val_f1 = val_f1
                self.best_val_loss = val_loss
                self.patience_counter = 0
                self.save_checkpoint(epoch, is_best=True)
            else:
                self.patience_counter += 1
            
            # Early stopping
            if self.patience_counter >= self.early_stopping_patience:
                print(f"\nEarly stopping triggered after {epoch + 1} epochs")
                print(f"Best Val F1: {self.best_val_f1:.4f}")
                break
        
        # Save final checkpoint
        self.save_checkpoint(epoch, filename="final_model.pt")
        
        # Save training history
        history_path = self.model_dir / "training_history.json"
        with open(history_path, "w") as f:
            json.dump(self.training_history, f, indent=2)
        
        self.writer.close()
        
        print("\nTraining complete!")
        print(f"Best Val F1: {self.best_val_f1:.4f}")
        print(f"Best Val Loss: {self.best_val_loss:.4f}")
        
        return self.training_history


def main():
    """Example usage of Trainer."""
    import yaml
    from src.data_preprocessing import DataPreprocessor
    from src.model import create_model
    
    # Load config
    with open("config.yaml", "r") as f:
        config = yaml.safe_load(f)
    
    # Load processed data
    preprocessor = DataPreprocessor(
        tokenizer_name=config["model"]["name"],
        max_length=config["data"]["max_length"]
    )
    
    train_encodings, val_encodings, _ = preprocessor.load_processed_data(
        config["data"]["processed_dir"]
    )
    
    # Create datasets
    train_dataset = FakeNewsDataset(train_encodings)
    val_dataset = FakeNewsDataset(val_encodings)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config["training"]["batch_size"],
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config["evaluation"]["batch_size"],
        shuffle=False
    )
    
    # Create model
    model = create_model(config)
    
    # Create trainer
    trainer = Trainer(model, train_loader, val_loader, config)
    
    # Train
    history = trainer.train()
    
    print("\nTraining history:")
    print(json.dumps(history, indent=2))


if __name__ == "__main__":
    main()
