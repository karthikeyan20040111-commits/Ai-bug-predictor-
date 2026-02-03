"""
Model Trainer for AI Bug Predictor.

Unified training interface for all model types with support for
cross-validation, class imbalance handling, and model comparison.

Author: AI Bug Predictor Research Team
"""

import logging
import time
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.model_selection import StratifiedKFold

try:
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler
    from imblearn.combine import SMOTETomek
    IMBLEARN_AVAILABLE = True
except ImportError:
    IMBLEARN_AVAILABLE = False

from .base_model import BaseModel
from .traditional_ml import (
    LogisticRegressionModel,
    RandomForestModel,
    SVMModel,
    create_model
)
from .neural_network import MLPClassifier

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Unified training interface for defect prediction models.
    
    Supports:
    - Training multiple model types
    - Cross-validation
    - Class imbalance handling (SMOTE, undersampling)
    - Training history tracking
    """
    
    AVAILABLE_MODELS = {
        'lr': LogisticRegressionModel,
        'rf': RandomForestModel,
        'svm': SVMModel,
        'mlp': MLPClassifier,
    }
    
    def __init__(
        self,
        random_state: int = 42,
        handle_imbalance: Optional[str] = 'class_weight',
        n_cv_folds: int = 5
    ):
        """
        Initialize the model trainer.
        
        Args:
            random_state: Random seed for reproducibility
            handle_imbalance: Imbalance handling method 
                             ('smote', 'undersample', 'class_weight', None)
            n_cv_folds: Number of cross-validation folds
        """
        self.random_state = random_state
        self.handle_imbalance = handle_imbalance
        self.n_cv_folds = n_cv_folds
        
        self._trained_models: Dict[str, BaseModel] = {}
        self._training_times: Dict[str, float] = {}
        self._cv_results: Dict[str, Dict] = {}
    
    def train_model(
        self,
        model_type: str,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **model_kwargs
    ) -> BaseModel:
        """
        Train a single model.
        
        Args:
            model_type: Type of model ('lr', 'rf', 'svm', 'mlp')
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (for neural networks)
            y_val: Validation labels
            **model_kwargs: Additional model-specific arguments
            
        Returns:
            Trained model instance
        """
        logger.info(f"Training {model_type} model")
        
        # Handle class imbalance
        X_resampled, y_resampled = self._handle_imbalance(X_train, y_train)
        
        # Create model
        if model_type in self.AVAILABLE_MODELS:
            model = self.AVAILABLE_MODELS[model_type](
                random_state=self.random_state,
                **model_kwargs
            )
        else:
            model = create_model(model_type, random_state=self.random_state, **model_kwargs)
        
        # Train
        start_time = time.time()
        
        if isinstance(model, MLPClassifier) and X_val is not None:
            model.fit(X_resampled, y_resampled, X_val=X_val, y_val=y_val)
        else:
            model.fit(X_resampled, y_resampled)
        
        training_time = time.time() - start_time
        
        self._trained_models[model_type] = model
        self._training_times[model_type] = training_time
        
        logger.info(f"{model_type} trained in {training_time:.2f}s")
        
        return model
    
    def train_all_models(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        model_types: Optional[List[str]] = None
    ) -> Dict[str, BaseModel]:
        """
        Train all specified models.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            model_types: List of model types to train (default: all)
            
        Returns:
            Dictionary of trained models
        """
        if model_types is None:
            model_types = list(self.AVAILABLE_MODELS.keys())
        
        for model_type in model_types:
            try:
                self.train_model(
                    model_type, X_train, y_train, X_val, y_val
                )
            except Exception as e:
                logger.error(f"Failed to train {model_type}: {e}")
        
        return self._trained_models
    
    def cross_validate(
        self,
        model_type: str,
        X: np.ndarray,
        y: np.ndarray,
        **model_kwargs
    ) -> Dict[str, Any]:
        """
        Perform cross-validation for a model.
        
        Args:
            model_type: Type of model
            X: Feature matrix
            y: Label vector
            **model_kwargs: Model-specific arguments
            
        Returns:
            Dictionary with CV results
        """
        logger.info(f"Cross-validating {model_type} with {self.n_cv_folds} folds")
        
        cv = StratifiedKFold(
            n_splits=self.n_cv_folds,
            shuffle=True,
            random_state=self.random_state
        )
        
        fold_results = []
        
        for fold_idx, (train_idx, val_idx) in enumerate(cv.split(X, y)):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            # Train model
            model = self.train_model(
                model_type, X_train, y_train, X_val, y_val, **model_kwargs
            )
            
            # Evaluate
            y_pred = model.predict(X_val)
            y_proba = model.predict_proba(X_val)[:, 1]
            
            from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
            
            fold_result = {
                'fold': fold_idx,
                'accuracy': accuracy_score(y_val, y_pred),
                'f1': f1_score(y_val, y_pred),
                'roc_auc': roc_auc_score(y_val, y_proba),
            }
            fold_results.append(fold_result)
            
            logger.debug(f"Fold {fold_idx}: accuracy={fold_result['accuracy']:.4f}")
        
        # Aggregate results
        cv_results = {
            'model_type': model_type,
            'n_folds': self.n_cv_folds,
            'folds': fold_results,
            'mean_accuracy': np.mean([r['accuracy'] for r in fold_results]),
            'std_accuracy': np.std([r['accuracy'] for r in fold_results]),
            'mean_f1': np.mean([r['f1'] for r in fold_results]),
            'std_f1': np.std([r['f1'] for r in fold_results]),
            'mean_roc_auc': np.mean([r['roc_auc'] for r in fold_results]),
            'std_roc_auc': np.std([r['roc_auc'] for r in fold_results]),
        }
        
        self._cv_results[model_type] = cv_results
        
        logger.info(
            f"{model_type} CV: accuracy={cv_results['mean_accuracy']:.4f}±{cv_results['std_accuracy']:.4f}, "
            f"F1={cv_results['mean_f1']:.4f}±{cv_results['std_f1']:.4f}"
        )
        
        return cv_results
    
    def _handle_imbalance(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Handle class imbalance in the training data.
        
        Args:
            X: Feature matrix
            y: Label vector
            
        Returns:
            Resampled (X, y) tuple
        """
        if self.handle_imbalance is None or self.handle_imbalance == 'class_weight':
            # class_weight is handled by the models themselves
            return X, y
        
        if not IMBLEARN_AVAILABLE:
            logger.warning("imbalanced-learn not available, skipping resampling")
            return X, y
        
        if self.handle_imbalance == 'smote':
            sampler = SMOTE(random_state=self.random_state)
        elif self.handle_imbalance == 'undersample':
            sampler = RandomUnderSampler(random_state=self.random_state)
        elif self.handle_imbalance == 'smote_tomek':
            sampler = SMOTETomek(random_state=self.random_state)
        else:
            logger.warning(f"Unknown imbalance method: {self.handle_imbalance}")
            return X, y
        
        logger.info(f"Applying {self.handle_imbalance} resampling")
        
        original_dist = np.bincount(y.astype(int))
        X_resampled, y_resampled = sampler.fit_resample(X, y)
        new_dist = np.bincount(y_resampled.astype(int))
        
        logger.info(f"Class distribution: {original_dist} -> {new_dist}")
        
        return X_resampled, y_resampled
    
    def get_trained_models(self) -> Dict[str, BaseModel]:
        """Get all trained models."""
        return self._trained_models.copy()
    
    def get_training_times(self) -> Dict[str, float]:
        """Get training times for all models."""
        return self._training_times.copy()
    
    def get_cv_results(self) -> Dict[str, Dict]:
        """Get cross-validation results."""
        return self._cv_results.copy()
    
    def get_best_model(self, metric: str = 'f1') -> Tuple[str, BaseModel]:
        """
        Get the best model based on CV results.
        
        Args:
            metric: Metric to use for comparison ('accuracy', 'f1', 'roc_auc')
            
        Returns:
            Tuple of (model_type, model)
        """
        if not self._cv_results:
            raise ValueError("No CV results available. Run cross_validate first.")
        
        metric_key = f'mean_{metric}'
        best_type = max(
            self._cv_results.keys(),
            key=lambda k: self._cv_results[k].get(metric_key, 0)
        )
        
        return best_type, self._trained_models.get(best_type)


def train_and_evaluate(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_types: Optional[List[str]] = None,
    random_state: int = 42
) -> Dict[str, Dict]:
    """
    Convenience function to train and evaluate multiple models.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        model_types: List of model types
        random_state: Random seed
        
    Returns:
        Dictionary with results for each model
    """
    if model_types is None:
        model_types = ['lr', 'rf', 'svm']
    
    trainer = ModelTrainer(random_state=random_state)
    results = {}
    
    for model_type in model_types:
        try:
            model = trainer.train_model(model_type, X_train, y_train)
            
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)[:, 1]
            
            from sklearn.metrics import (
                accuracy_score, precision_score, recall_score,
                f1_score, roc_auc_score
            )
            
            results[model_type] = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred),
                'recall': recall_score(y_test, y_pred),
                'f1': f1_score(y_test, y_pred),
                'roc_auc': roc_auc_score(y_test, y_proba),
                'training_time': trainer.get_training_times().get(model_type, 0),
            }
            
        except Exception as e:
            logger.error(f"Error with {model_type}: {e}")
            results[model_type] = {'error': str(e)}
    
    return results
