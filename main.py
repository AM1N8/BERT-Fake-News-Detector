"""
Fake News Detection System - Main Entry Point

This script provides a command-line interface for the fake news detection system.
"""

import argparse
import yaml
import sys
from pathlib import Path

from src.data_preprocessing import DataPreprocessor
from src.model import create_model
from src.training import Trainer
from src.evaluation import Evaluator
from src.inference import FakeNewsPredictor
from src.visualization import Visualizer

import torch
from torch.utils.data import DataLoader
from src.data_preprocessing import FakeNewsDataset


def load_config(config_path: str = "config.yaml") -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def preprocess_data(config: dict):
    """Run data preprocessing pipeline."""
    print("="*60)
    print("DATA PREPROCESSING")
    print("="*60)
    
    preprocessor = DataPreprocessor(
        tokenizer_name=config['model']['name'],
        max_length=config['data']['max_length'],
        cache_dir=config['data'].get('cache_dir')
    )
    
    # Load dataset
    preprocessor.load_dataset(
        config['data']['dataset_name'],
        config['data']['raw_dir']
    )
    
    # Preprocess
    preprocessor.preprocess_data()
    
    # Create splits
    preprocessor.create_splits(
        test_size=config['data']['test_split'],
        val_size=config['data']['val_split'],
        random_state=config['training']['seed']
    )
    
    # Save processed data
    preprocessor.save_processed_data(config['data']['processed_dir'])
    
    print("\nPreprocessing complete!")


def train_model(config: dict):
    """Train the fake news detection model."""
    print("="*60)
    print("MODEL TRAINING")
    print("="*60)
    
    # Load processed data
    preprocessor = DataPreprocessor(
        tokenizer_name=config['model']['name'],
        max_length=config['data']['max_length']
    )
    
    train_encodings, val_encodings, _ = preprocessor.load_processed_data(
        config['data']['processed_dir']
    )
    
    # Create datasets
    train_dataset = FakeNewsDataset(train_encodings)
    val_dataset = FakeNewsDataset(val_encodings)
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['training']['batch_size'],
        shuffle=True
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['evaluation']['batch_size'],
        shuffle=False
    )
    
    # Create model
    model = create_model(config)
    
    # Train
    trainer = Trainer(model, train_loader, val_loader, config)
    history = trainer.train()
    
    print("\nTraining complete!")
    print(f"Best Validation F1: {max(history['val_f1']):.4f}")


def evaluate_model(config: dict):
    """Evaluate the trained model."""
    print("="*60)
    print("MODEL EVALUATION")
    print("="*60)
    
    # Load test data
    preprocessor = DataPreprocessor(
        tokenizer_name=config['model']['name'],
        max_length=config['data']['max_length']
    )
    
    _, _, test_encodings = preprocessor.load_processed_data(
        config['data']['processed_dir']
    )
    
    test_dataset = FakeNewsDataset(test_encodings)
    test_loader = DataLoader(
        test_dataset,
        batch_size=config['evaluation']['batch_size'],
        shuffle=False
    )
    
    # Load model
    from src.model import FakeNewsDetector
    model = FakeNewsDetector(
        model_name=config['model']['name'],
        num_labels=config['model']['num_labels'],
        dropout=config['model']['dropout']
    )
    
    checkpoint_path = Path(config['paths']['model_dir']) / 'saved_models' / 'best_model.pt'
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate
    evaluator = Evaluator(model, test_loader)
    evaluator.predict()
    evaluator.print_summary()
    
    # Save results
    evaluator.save_results(config['paths']['metrics_dir'])
    
    print("\nEvaluation complete!")


def predict_text(config: dict, text: str):
    """Predict whether a text is fake or real news."""
    model_path = Path(config['paths']['model_dir']) / 'saved_models' / 'best_model.pt'
    
    if not model_path.exists():
        print(f"Error: Model not found at {model_path}")
        print("Please train a model first using: python main.py --mode train")
        return
    
    predictor = FakeNewsPredictor(
        model_path=str(model_path),
        tokenizer_name=config['model']['name'],
        max_length=config['data']['max_length']
    )
    
    result = predictor.predict(text)
    
    print("\n" + "="*60)
    print("PREDICTION RESULT")
    print("="*60)
    print(f"\nText: {text}")
    print(f"\nPrediction: {result['label']}")
    print(f"Confidence: {result['confidence']:.2%}")
    print(f"Fake Probability: {result['fake_probability']:.2%}")
    print(f"Real Probability: {result['real_probability']:.2%}")
    print("="*60)


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="Fake News Detection System using BERT/DistilBERT"
    )
    
    parser.add_argument(
        '--mode',
        type=str,
        choices=['preprocess', 'train', 'evaluate', 'predict'],
        required=True,
        help='Operation mode'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='config.yaml',
        help='Path to configuration file'
    )
    
    parser.add_argument(
        '--text',
        type=str,
        help='Text to predict (for predict mode)'
    )
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    
    # Execute based on mode
    if args.mode == 'preprocess':
        preprocess_data(config)
    elif args.mode == 'train':
        train_model(config)
    elif args.mode == 'evaluate':
        evaluate_model(config)
    elif args.mode == 'predict':
        if not args.text:
            print("Error: --text argument required for predict mode")
            sys.exit(1)
        predict_text(config, args.text)


if __name__ == "__main__":
    main()
