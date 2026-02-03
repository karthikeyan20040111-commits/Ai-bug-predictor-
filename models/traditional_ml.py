"""
Traditional Machine Learning Models for AI Bug Predictor.

Implements Logistic Regression, Random Forest, and SVM classifiers
for software defect prediction.

Author: AI Bug Predictor Research Team
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

from .base_model import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LogisticRegressionModel(BaseModel):
    """
    Logistic Regression classifier for defect prediction.
    
    Uses L2 regularization by default with configurable parameters.
    """
    
    DEFAULT_PARAMS = {
        'C': 1.0,
        'penalty': 'l2',
        'solver': 'lbfgs',
        'max_iter': 1000,
        'class_weight': 'balanced',
    }
    
    def __init__(self, random_state: int = 42, **kwargs):
        """
        Initialize Logistic Regression model.
        
        Args:
            random_state: Random seed
            **kwargs: Override default parameters
        """
        super().__init__(name="LogisticRegression", random_state=random_state)
        
        self._hyperparameters = {**self.DEFAULT_PARAMS, **kwargs}
        self._hyperparameters['random_state'] = random_state
        
        self._model = LogisticRegression(**self._hyperparameters)
    
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> 'LogisticRegressionModel':
        """Train the logistic regression model."""
        logger.info(f"Training {self.name} on {X.shape[0]} samples")
        
        self._model.fit(X, y)
        self._fitted = True
        
        logger.info(f"Training complete. Coefficients shape: {self._model.coef_.shape}")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        return self._model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        return self._model.predict_proba(X)
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature importance (absolute coefficients)."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted first")
        return np.abs(self._model.coef_[0])


class RandomForestModel(BaseModel):
    """
    Random Forest classifier for defect prediction.
    
    Ensemble method with configurable number of trees and depth.
    """
    
    DEFAULT_PARAMS = {
        'n_estimators': 100,
        'max_depth': None,
        'min_samples_split': 2,
        'min_samples_leaf': 1,
        'class_weight': 'balanced',
        'n_jobs': -1,
    }
    
    def __init__(self, random_state: int = 42, **kwargs):
        """
        Initialize Random Forest model.
        
        Args:
            random_state: Random seed
            **kwargs: Override default parameters
        """
        super().__init__(name="RandomForest", random_state=random_state)
        
        self._hyperparameters = {**self.DEFAULT_PARAMS, **kwargs}
        self._hyperparameters['random_state'] = random_state
        
        self._model = RandomForestClassifier(**self._hyperparameters)
    
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> 'RandomForestModel':
        """Train the random forest model."""
        logger.info(f"Training {self.name} on {X.shape[0]} samples with {self._hyperparameters['n_estimators']} trees")
        
        self._model.fit(X, y)
        self._fitted = True
        
        logger.info(f"Training complete. OOB score: {getattr(self._model, 'oob_score_', 'N/A')}")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        return self._model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        return self._model.predict_proba(X)
    
    def get_feature_importance(self) -> np.ndarray:
        """Get feature importance from the forest."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted first")
        return self._model.feature_importances_


class SVMModel(BaseModel):
    """
    Support Vector Machine classifier for defect prediction.
    
    Supports linear and RBF kernels with probability estimation.
    """
    
    DEFAULT_PARAMS = {
        'C': 1.0,
        'kernel': 'rbf',
        'gamma': 'scale',
        'class_weight': 'balanced',
        'probability': True,  # Enable probability estimates
    }
    
    def __init__(self, random_state: int = 42, **kwargs):
        """
        Initialize SVM model.
        
        Args:
            random_state: Random seed
            **kwargs: Override default parameters
        """
        super().__init__(name="SVM", random_state=random_state)
        
        self._hyperparameters = {**self.DEFAULT_PARAMS, **kwargs}
        self._hyperparameters['random_state'] = random_state
        
        self._model = SVC(**self._hyperparameters)
    
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs) -> 'SVMModel':
        """Train the SVM model."""
        logger.info(f"Training {self.name} with {self._hyperparameters['kernel']} kernel on {X.shape[0]} samples")
        
        self._model.fit(X, y)
        self._fitted = True
        
        n_sv = self._model.n_support_
        logger.info(f"Training complete. Support vectors per class: {n_sv}")
        return self
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        return self._model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        return self._model.predict_proba(X)


class HyperparameterTuner:
    """
    Hyperparameter tuning for traditional ML models.
    """
    
    # Parameter grids for each model type
    PARAM_GRIDS = {
        'LogisticRegression': {
            'C': [0.001, 0.01, 0.1, 1.0, 10.0, 100.0],
            'penalty': ['l2'],
            'solver': ['lbfgs', 'saga'],
        },
        'RandomForest': {
            'n_estimators': [50, 100, 200],
            'max_depth': [5, 10, 20, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
        },
        'SVM': {
            'C': [0.1, 1.0, 10.0],
            'kernel': ['linear', 'rbf'],
            'gamma': ['scale', 'auto'],
        },
    }
    
    def __init__(
        self,
        method: str = 'grid',
        cv: int = 5,
        scoring: str = 'f1',
        n_iter: int = 20,
        random_state: int = 42
    ):
        """
        Initialize hyperparameter tuner.
        
        Args:
            method: Search method ('grid' or 'random')
            cv: Number of cross-validation folds
            scoring: Scoring metric for evaluation
            n_iter: Number of iterations for random search
            random_state: Random seed
        """
        self.method = method
        self.cv = cv
        self.scoring = scoring
        self.n_iter = n_iter
        self.random_state = random_state
        
        self._best_params: Dict[str, Any] = {}
        self._best_score: float = 0.0
    
    def tune(
        self,
        model: BaseModel,
        X: np.ndarray,
        y: np.ndarray,
        param_grid: Optional[Dict] = None
    ) -> Tuple[Dict[str, Any], float]:
        """
        Tune hyperparameters for a model.
        
        Args:
            model: Model to tune
            X: Feature matrix
            y: Labels
            param_grid: Custom parameter grid (uses default if None)
            
        Returns:
            Tuple of (best_params, best_score)
        """
        if param_grid is None:
            param_grid = self.PARAM_GRIDS.get(model.name, {})
        
        if not param_grid:
            logger.warning(f"No parameter grid for {model.name}, skipping tuning")
            return {}, 0.0
        
        logger.info(f"Tuning {model.name} with {self.method} search")
        
        if self.method == 'grid':
            search = GridSearchCV(
                model._model,
                param_grid,
                cv=self.cv,
                scoring=self.scoring,
                n_jobs=-1
            )
        else:
            search = RandomizedSearchCV(
                model._model,
                param_grid,
                n_iter=self.n_iter,
                cv=self.cv,
                scoring=self.scoring,
                random_state=self.random_state,
                n_jobs=-1
            )
        
        search.fit(X, y)
        
        self._best_params = search.best_params_
        self._best_score = search.best_score_
        
        logger.info(f"Best params: {self._best_params}")
        logger.info(f"Best {self.scoring} score: {self._best_score:.4f}")
        
        return self._best_params, self._best_score
    
    def get_tuned_model(self, model_class: type, **kwargs) -> BaseModel:
        """
        Get a new model instance with best parameters.
        
        Args:
            model_class: Model class to instantiate
            **kwargs: Additional arguments
            
        Returns:
            Model with best parameters
        """
        params = {**self._best_params, **kwargs}
        return model_class(**params)


def create_model(
    model_type: str,
    random_state: int = 42,
    **kwargs
) -> BaseModel:
    """
    Factory function to create a model by type.
    
    Args:
        model_type: Type of model ('lr', 'rf', 'svm')
        random_state: Random seed
        **kwargs: Model-specific parameters
        
    Returns:
        Initialized model instance
    """
    model_map = {
        'lr': LogisticRegressionModel,
        'logistic': LogisticRegressionModel,
        'logisticregression': LogisticRegressionModel,
        'rf': RandomForestModel,
        'randomforest': RandomForestModel,
        'random_forest': RandomForestModel,
        'svm': SVMModel,
    }
    
    model_type_lower = model_type.lower().replace(' ', '').replace('-', '')
    
    if model_type_lower not in model_map:
        raise ValueError(f"Unknown model type: {model_type}. Available: {list(model_map.keys())}")
    
    return model_map[model_type_lower](random_state=random_state, **kwargs)
