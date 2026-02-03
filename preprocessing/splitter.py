"""
Data Splitter Module for AI Bug Predictor.

Handles train/validation/test splitting with stratification
and cross-validation fold generation.

Author: AI Bug Predictor Research Team
"""

import logging
from typing import Dict, Iterator, List, Optional, Tuple, Union

import numpy as np
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    KFold,
    RepeatedStratifiedKFold
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DataSplitter:
    """
    Data splitting utility for defect prediction experiments.
    
    Provides reproducible train/validation/test splits with
    stratification support for imbalanced datasets.
    
    Attributes:
        train_ratio: Proportion of data for training
        val_ratio: Proportion of data for validation
        test_ratio: Proportion of data for testing
        random_state: Random seed for reproducibility
    """
    
    def __init__(
        self,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
        random_state: int = 42
    ):
        """
        Initialize the data splitter.
        
        Args:
            train_ratio: Proportion for training set
            val_ratio: Proportion for validation set
            test_ratio: Proportion for test set
            random_state: Random seed for reproducibility
            
        Raises:
            ValueError: If ratios don't sum to 1.0
        """
        total = train_ratio + val_ratio + test_ratio
        if not np.isclose(total, 1.0):
            raise ValueError(f"Ratios must sum to 1.0, got {total}")
        
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.random_state = random_state
        
    def split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        stratify: bool = True
    ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
        """
        Split data into train, validation, and test sets.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
            y: Label vector of shape (n_samples,)
            stratify: Whether to maintain class distribution in splits
            
        Returns:
            Dictionary with 'train', 'val', 'test' keys containing (X, y) tuples
        """
        stratify_labels = y if stratify else None
        
        # First split: train vs (val + test)
        val_test_ratio = self.val_ratio + self.test_ratio
        
        X_train, X_temp, y_train, y_temp = train_test_split(
            X, y,
            test_size=val_test_ratio,
            stratify=stratify_labels,
            random_state=self.random_state
        )
        
        # Second split: val vs test
        test_ratio_adjusted = self.test_ratio / val_test_ratio
        stratify_temp = y_temp if stratify else None
        
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp, y_temp,
            test_size=test_ratio_adjusted,
            stratify=stratify_temp,
            random_state=self.random_state
        )
        
        splits = {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test)
        }
        
        # Log split statistics
        self._log_split_stats(splits)
        
        return splits
    
    def split_indices(
        self,
        n_samples: int,
        y: np.ndarray,
        stratify: bool = True
    ) -> Dict[str, np.ndarray]:
        """
        Generate split indices instead of actual data.
        
        Args:
            n_samples: Total number of samples
            y: Label vector for stratification
            stratify: Whether to stratify
            
        Returns:
            Dictionary with 'train', 'val', 'test' keys containing index arrays
        """
        indices = np.arange(n_samples)
        
        splits = self.split(indices.reshape(-1, 1), y, stratify)
        
        return {
            'train': splits['train'][0].ravel(),
            'val': splits['val'][0].ravel(),
            'test': splits['test'][0].ravel()
        }
    
    def _log_split_stats(self, splits: Dict[str, Tuple[np.ndarray, np.ndarray]]):
        """Log statistics about the data splits."""
        for split_name, (X, y) in splits.items():
            class_counts = np.bincount(y.astype(int))
            class_ratio = class_counts[1] / class_counts[0] if len(class_counts) > 1 else 0
            
            logger.info(
                f"{split_name.capitalize()} set: {len(y)} samples, "
                f"class distribution: {class_counts.tolist()}, "
                f"defect ratio: {class_ratio:.3f}"
            )


class CrossValidator:
    """
    Cross-validation generator for defect prediction.
    
    Supports stratified k-fold and repeated stratified k-fold.
    """
    
    def __init__(
        self,
        n_splits: int = 5,
        n_repeats: int = 1,
        stratified: bool = True,
        random_state: int = 42
    ):
        """
        Initialize cross-validator.
        
        Args:
            n_splits: Number of folds
            n_repeats: Number of times to repeat the cross-validation
            stratified: Whether to use stratified folds
            random_state: Random seed
        """
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.stratified = stratified
        self.random_state = random_state
        
        self._cv = self._create_cv()
        
    def _create_cv(self):
        """Create the appropriate cross-validator."""
        if self.n_repeats > 1:
            if self.stratified:
                return RepeatedStratifiedKFold(
                    n_splits=self.n_splits,
                    n_repeats=self.n_repeats,
                    random_state=self.random_state
                )
            else:
                raise NotImplementedError("Repeated non-stratified CV not implemented")
        else:
            if self.stratified:
                return StratifiedKFold(
                    n_splits=self.n_splits,
                    shuffle=True,
                    random_state=self.random_state
                )
            else:
                return KFold(
                    n_splits=self.n_splits,
                    shuffle=True,
                    random_state=self.random_state
                )
    
    def split(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate cross-validation splits.
        
        Args:
            X: Feature matrix
            y: Label vector
            
        Yields:
            Tuple of (train_indices, test_indices)
        """
        for train_idx, test_idx in self._cv.split(X, y):
            yield train_idx, test_idx
    
    def get_n_splits(self) -> int:
        """Get total number of splits."""
        return self.n_splits * self.n_repeats
    
    def generate_fold_data(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Iterator[Dict[str, Tuple[np.ndarray, np.ndarray]]]:
        """
        Generate actual data for each fold.
        
        Args:
            X: Feature matrix
            y: Label vector
            
        Yields:
            Dictionary with 'train' and 'test' tuples of (X, y)
        """
        for fold_idx, (train_idx, test_idx) in enumerate(self.split(X, y)):
            fold_data = {
                'train': (X[train_idx], y[train_idx]),
                'test': (X[test_idx], y[test_idx]),
                'fold_idx': fold_idx
            }
            
            logger.debug(
                f"Fold {fold_idx}: train={len(train_idx)}, test={len(test_idx)}"
            )
            
            yield fold_data


class TemporalSplitter:
    """
    Temporal splitting for time-aware defect prediction.
    
    Ensures no data leakage by using only past data for training.
    """
    
    def __init__(
        self,
        n_splits: int = 5,
        min_train_ratio: float = 0.2
    ):
        """
        Initialize temporal splitter.
        
        Args:
            n_splits: Number of temporal splits
            min_train_ratio: Minimum proportion of data for training
        """
        self.n_splits = n_splits
        self.min_train_ratio = min_train_ratio
    
    def split(
        self,
        X: np.ndarray,
        y: np.ndarray,
        timestamps: Optional[np.ndarray] = None
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Generate temporal splits.
        
        Args:
            X: Feature matrix
            y: Label vector
            timestamps: Optional array of timestamps (uses index if None)
            
        Yields:
            Tuple of (train_indices, test_indices)
        """
        n_samples = len(y)
        
        if timestamps is not None:
            # Sort by timestamp
            order = np.argsort(timestamps)
        else:
            # Assume data is already ordered
            order = np.arange(n_samples)
        
        min_train_size = int(n_samples * self.min_train_ratio)
        test_size = (n_samples - min_train_size) // self.n_splits
        
        for i in range(self.n_splits):
            train_end = min_train_size + i * test_size
            test_start = train_end
            test_end = train_end + test_size
            
            if test_end > n_samples:
                test_end = n_samples
            
            train_idx = order[:train_end]
            test_idx = order[test_start:test_end]
            
            if len(test_idx) == 0:
                break
            
            logger.debug(
                f"Temporal split {i}: train={len(train_idx)}, test={len(test_idx)}"
            )
            
            yield train_idx, test_idx


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    stratify: bool = True,
    random_state: int = 42
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """
    Convenience function for splitting a dataset.
    
    Args:
        X: Feature matrix
        y: Label vector
        train_ratio: Training set proportion
        val_ratio: Validation set proportion
        test_ratio: Test set proportion
        stratify: Whether to stratify splits
        random_state: Random seed
        
    Returns:
        Dictionary with split data
    """
    splitter = DataSplitter(
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        random_state=random_state
    )
    return splitter.split(X, y, stratify=stratify)
