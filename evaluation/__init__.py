# Evaluation module initialization
"""
Evaluation utilities for AI Bug Predictor.
Computes metrics and provides model comparison framework.
"""

from .metrics import MetricsCalculator
from .comparison import ModelComparison

__all__ = ['MetricsCalculator', 'ModelComparison']
