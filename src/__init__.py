"""
BERT-based Fake News Detection System

A production-ready fake news detection system using transformer models (BERT/DistilBERT).
"""

__version__ = "1.0.0"
__author__ = "Your Name"

from src.data_preprocessing import DataPreprocessor
from src.model import FakeNewsDetector
from src.training import Trainer
from src.evaluation import Evaluator
from src.visualization import Visualizer
from src.inference import FakeNewsPredictor

__all__ = [
    "DataPreprocessor",
    "FakeNewsDetector",
    "Trainer",
    "Evaluator",
    "Visualizer",
    "FakeNewsPredictor",
]
