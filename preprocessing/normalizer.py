"""
Feature Normalizer Module for AI Bug Predictor.

Provides various normalization and scaling techniques for 
software metrics and code features.

Author: AI Bug Predictor Research Team
"""

import logging
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    PowerTransformer,
    QuantileTransformer
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureNormalizer:
    """
    Feature normalization and scaling for defect prediction.
    
    Supports multiple scaling strategies and handles outliers
    commonly found in software metrics.
    
    Attributes:
        method: Scaling method to use
        scaler: The underlying sklearn scaler object
        fitted: Whether the scaler has been fitted
    """
    
    SUPPORTED_METHODS = [
        'standard',      # StandardScaler (z-score normalization)
        'minmax',        # MinMaxScaler (0-1 range)
        'robust',        # RobustScaler (handles outliers)
        'power',         # PowerTransformer (Gaussian-like)
        'quantile',      # QuantileTransformer (uniform/normal)
        'log',           # Log transformation
        'none'           # No normalization
    ]
    
    def __init__(self, method: str = 'standard'):
        """
        Initialize the feature normalizer.
        
        Args:
            method: Normalization method to use
            
        Raises:
            ValueError: If method is not supported
        """
        if method not in self.SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported method: {method}. "
                f"Supported: {self.SUPPORTED_METHODS}"
            )
        
        self.method = method
        self.scaler = self._create_scaler()
        self.fitted = False
        self._feature_names: Optional[List[str]] = None
        self._log_offset: float = 1e-8  # Small offset for log transform
        
    def _create_scaler(self):
        """Create the appropriate sklearn scaler."""
        if self.method == 'standard':
            return StandardScaler()
        elif self.method == 'minmax':
            return MinMaxScaler()
        elif self.method == 'robust':
            return RobustScaler()
        elif self.method == 'power':
            return PowerTransformer(method='yeo-johnson')
        elif self.method == 'quantile':
            return QuantileTransformer(output_distribution='normal', random_state=42)
        else:
            return None
    
    def fit(self, X: np.ndarray, feature_names: Optional[List[str]] = None) -> 'FeatureNormalizer':
        """
        Fit the normalizer to the training data.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            feature_names: Optional names for the features
            
        Returns:
            self for method chaining
        """
        self._feature_names = feature_names
        
        if self.method == 'none':
            self.fitted = True
            return self
        
        if self.method == 'log':
            # For log transform, we just need to store the offset
            self.fitted = True
            return self
        
        # Handle infinite values
        X_clean = self._clean_data(X)
        
        self.scaler.fit(X_clean)
        self.fitted = True
        
        logger.info(f"Fitted {self.method} normalizer on {X.shape[0]} samples")
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform features using the fitted normalizer.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            
        Returns:
            Transformed feature matrix
            
        Raises:
            RuntimeError: If normalizer hasn't been fitted
        """
        if not self.fitted:
            raise RuntimeError("Normalizer must be fitted before transform")
        
        if self.method == 'none':
            return X.copy()
        
        # Clean data
        X_clean = self._clean_data(X)
        
        if self.method == 'log':
            return self._log_transform(X_clean)
        
        return self.scaler.transform(X_clean)
    
    def fit_transform(self, X: np.ndarray, feature_names: Optional[List[str]] = None) -> np.ndarray:
        """
        Fit and transform in one step.
        
        Args:
            X: Feature matrix
            feature_names: Optional feature names
            
        Returns:
            Transformed feature matrix
        """
        return self.fit(X, feature_names).transform(X)
    
    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Reverse the normalization transformation.
        
        Args:
            X: Normalized feature matrix
            
        Returns:
            Original-scale feature matrix
        """
        if not self.fitted:
            raise RuntimeError("Normalizer must be fitted before inverse_transform")
        
        if self.method == 'none':
            return X.copy()
        
        if self.method == 'log':
            return np.exp(X) - self._log_offset
        
        return self.scaler.inverse_transform(X)
    
    def _clean_data(self, X: np.ndarray) -> np.ndarray:
        """Clean data by handling infinity and NaN values."""
        X_clean = X.copy().astype(np.float64)
        
        # Replace infinity with large finite values
        X_clean = np.where(np.isinf(X_clean), np.nan, X_clean)
        
        # Impute NaN with column median
        for col_idx in range(X_clean.shape[1]):
            col = X_clean[:, col_idx]
            mask = np.isnan(col)
            if mask.any():
                median_val = np.nanmedian(col)
                if np.isnan(median_val):
                    median_val = 0.0
                X_clean[mask, col_idx] = median_val
        
        return X_clean
    
    def _log_transform(self, X: np.ndarray) -> np.ndarray:
        """Apply log transformation with offset for zero/negative values."""
        # Shift data to be positive
        X_shifted = X - X.min(axis=0) + self._log_offset
        return np.log(X_shifted)
    
    def get_feature_statistics(self, X: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Compute feature statistics before and after normalization.
        
        Args:
            X: Feature matrix
            
        Returns:
            Dictionary containing statistics
        """
        X_transformed = self.transform(X) if self.fitted else X
        
        stats = {
            'original_mean': np.mean(X, axis=0),
            'original_std': np.std(X, axis=0),
            'original_min': np.min(X, axis=0),
            'original_max': np.max(X, axis=0),
            'transformed_mean': np.mean(X_transformed, axis=0),
            'transformed_std': np.std(X_transformed, axis=0),
            'transformed_min': np.min(X_transformed, axis=0),
            'transformed_max': np.max(X_transformed, axis=0),
        }
        
        return stats


class OutlierHandler:
    """
    Handle outliers in software metric features.
    
    Provides multiple strategies for outlier detection and handling.
    """
    
    METHODS = ['clip', 'winsorize', 'remove', 'none']
    
    def __init__(self, method: str = 'clip', threshold: float = 3.0):
        """
        Initialize outlier handler.
        
        Args:
            method: How to handle outliers ('clip', 'winsorize', 'remove', 'none')
            threshold: Number of standard deviations for outlier detection
        """
        if method not in self.METHODS:
            raise ValueError(f"Unsupported method: {method}")
        
        self.method = method
        self.threshold = threshold
        self._bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None
        
    def fit(self, X: np.ndarray) -> 'OutlierHandler':
        """
        Compute outlier bounds from training data.
        
        Args:
            X: Feature matrix
            
        Returns:
            self for method chaining
        """
        mean = np.mean(X, axis=0)
        std = np.std(X, axis=0)
        
        # Avoid division by zero
        std = np.where(std == 0, 1.0, std)
        
        lower_bound = mean - self.threshold * std
        upper_bound = mean + self.threshold * std
        
        self._bounds = (lower_bound, upper_bound)
        return self
    
    def transform(self, X: np.ndarray) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Apply outlier handling to features.
        
        Args:
            X: Feature matrix
            
        Returns:
            Transformed matrix (and mask if method='remove')
        """
        if self._bounds is None:
            raise RuntimeError("OutlierHandler must be fitted first")
        
        if self.method == 'none':
            return X
        
        lower, upper = self._bounds
        X_transformed = X.copy()
        
        if self.method == 'clip':
            X_transformed = np.clip(X_transformed, lower, upper)
            
        elif self.method == 'winsorize':
            # Replace outliers with boundary values
            for col_idx in range(X.shape[1]):
                col = X_transformed[:, col_idx]
                col[col < lower[col_idx]] = lower[col_idx]
                col[col > upper[col_idx]] = upper[col_idx]
                X_transformed[:, col_idx] = col
                
        elif self.method == 'remove':
            # Create mask of non-outlier rows
            is_outlier = np.any(
                (X < lower) | (X > upper),
                axis=1
            )
            return X[~is_outlier], ~is_outlier
        
        return X_transformed
    
    def fit_transform(self, X: np.ndarray) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Fit and transform in one step."""
        return self.fit(X).transform(X)
    
    def detect_outliers(self, X: np.ndarray) -> np.ndarray:
        """
        Detect outliers in the data.
        
        Args:
            X: Feature matrix
            
        Returns:
            Boolean mask where True indicates an outlier row
        """
        if self._bounds is None:
            raise RuntimeError("OutlierHandler must be fitted first")
        
        lower, upper = self._bounds
        return np.any((X < lower) | (X > upper), axis=1)
    
    def get_outlier_statistics(self, X: np.ndarray) -> Dict[str, any]:
        """
        Get statistics about outliers in the data.
        
        Args:
            X: Feature matrix
            
        Returns:
            Dictionary with outlier statistics
        """
        outlier_mask = self.detect_outliers(X)
        
        return {
            'total_samples': len(X),
            'outlier_samples': int(np.sum(outlier_mask)),
            'outlier_percentage': float(np.mean(outlier_mask) * 100),
            'outliers_per_feature': np.sum(
                (X < self._bounds[0]) | (X > self._bounds[1]),
                axis=0
            ).tolist()
        }
