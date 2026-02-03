"""
Base Model Abstract Class for AI Bug Predictor.

Defines the interface that all models must implement.

Author: AI Bug Predictor Research Team
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import numpy as np


class BaseModel(ABC):
    """
    Abstract base class for all defect prediction models.
    
    All models must implement the core methods: fit, predict, predict_proba.
    """
    
    def __init__(self, name: str, random_state: int = 42):
        """
        Initialize the base model.
        
        Args:
            name: Model name for identification
            random_state: Random seed for reproducibility
        """
        self.name = name
        self.random_state = random_state
        self._fitted = False
        self._model = None
        self._hyperparameters: Dict[str, Any] = {}
    
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> 'BaseModel':
        """
        Train the model on the given data.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            y: Label vector of shape (n_samples,)
            **kwargs: Additional training arguments
            
        Returns:
            self for method chaining
        """
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions on new data.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            
        Returns:
            Predicted labels of shape (n_samples,)
        """
        pass
    
    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predict class probabilities.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            
        Returns:
            Probability matrix of shape (n_samples, n_classes)
        """
        pass
    
    def get_params(self) -> Dict[str, Any]:
        """Get model hyperparameters."""
        return self._hyperparameters.copy()
    
    def set_params(self, **params) -> 'BaseModel':
        """Set model hyperparameters."""
        self._hyperparameters.update(params)
        return self
    
    def is_fitted(self) -> bool:
        """Check if model has been fitted."""
        return self._fitted
    
    def save(self, path: str):
        """Save model to disk."""
        import pickle
        with open(path, 'wb') as f:
            pickle.dump(self, f)
    
    @classmethod
    def load(cls, path: str) -> 'BaseModel':
        """Load model from disk."""
        import pickle
        with open(path, 'rb') as f:
            return pickle.load(f)
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name='{self.name}', fitted={self._fitted})"
