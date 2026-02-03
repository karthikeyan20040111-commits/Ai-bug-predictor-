"""
Metrics Calculation Module for AI Bug Predictor.

Computes comprehensive evaluation metrics for defect prediction models.

Author: AI Bug Predictor Research Team
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    matthews_corrcoef,
    cohen_kappa_score,
)

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MetricsCalculator:
    """
    Calculate and aggregate evaluation metrics for defect prediction.
    
    Computes:
    - Accuracy
    - Precision, Recall, F1-Score
    - ROC-AUC
    - Confusion Matrix
    - Matthews Correlation Coefficient
    - Cohen's Kappa
    """
    
    def __init__(self, average: str = 'binary'):
        """
        Initialize metrics calculator.
        
        Args:
            average: Averaging method for multi-class ('binary', 'macro', 'weighted')
        """
        self.average = average
        
    def calculate_all_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Calculate all available metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_proba: Predicted probabilities (for ROC-AUC)
            
        Returns:
            Dictionary of metric names and values
        """
        metrics = {}
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average=self.average, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average=self.average, zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, average=self.average, zero_division=0)
        
        # Additional metrics
        metrics['mcc'] = matthews_corrcoef(y_true, y_pred)
        metrics['kappa'] = cohen_kappa_score(y_true, y_pred)
        
        # ROC-AUC (requires probabilities)
        if y_proba is not None:
            try:
                if len(y_proba.shape) > 1 and y_proba.shape[1] > 1:
                    # Multi-class probabilities, use positive class
                    metrics['roc_auc'] = roc_auc_score(y_true, y_proba[:, 1])
                else:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
            except Exception as e:
                logger.warning(f"Could not compute ROC-AUC: {e}")
                metrics['roc_auc'] = 0.0
        
        # Confusion matrix components
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            metrics['true_negatives'] = int(tn)
            metrics['false_positives'] = int(fp)
            metrics['false_negatives'] = int(fn)
            metrics['true_positives'] = int(tp)
            
            # Derived metrics
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            metrics['false_positive_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            metrics['false_negative_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0.0
        
        return metrics
    
    def get_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        normalize: Optional[str] = None
    ) -> np.ndarray:
        """
        Get confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            normalize: Normalization mode ('true', 'pred', 'all', None)
            
        Returns:
            Confusion matrix
        """
        return confusion_matrix(y_true, y_pred, normalize=normalize)
    
    def get_classification_report(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        target_names: Optional[List[str]] = None
    ) -> str:
        """
        Get detailed classification report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            target_names: Names for classes
            
        Returns:
            Classification report as string
        """
        if target_names is None:
            target_names = ['clean', 'defective']
        
        return classification_report(y_true, y_pred, target_names=target_names)
    
    def calculate_imbalance_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """
        Calculate metrics specifically for imbalanced datasets.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            
        Returns:
            Dictionary of imbalance-aware metrics
        """
        # Geometric mean of sensitivity and specificity
        cm = confusion_matrix(y_true, y_pred)
        if cm.shape == (2, 2):
            tn, fp, fn, tp = cm.ravel()
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
            g_mean = np.sqrt(sensitivity * specificity)
        else:
            g_mean = 0.0
        
        return {
            'g_mean': g_mean,
            'balanced_accuracy': (sensitivity + specificity) / 2 if cm.shape == (2, 2) else 0.0,
        }
    
    def format_metrics(
        self,
        metrics: Dict[str, float],
        decimals: int = 4
    ) -> Dict[str, str]:
        """
        Format metrics for display.
        
        Args:
            metrics: Dictionary of metrics
            decimals: Number of decimal places
            
        Returns:
            Dictionary with formatted values
        """
        formatted = {}
        for key, value in metrics.items():
            if isinstance(value, float):
                formatted[key] = f"{value:.{decimals}f}"
            else:
                formatted[key] = str(value)
        return formatted


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> Dict[str, float]:
    """
    Convenience function to evaluate a model.
    
    Args:
        model: Trained model with predict and predict_proba methods
        X_test: Test features
        y_test: Test labels
        
    Returns:
        Dictionary of metrics
    """
    calculator = MetricsCalculator()
    
    y_pred = model.predict(X_test)
    
    try:
        y_proba = model.predict_proba(X_test)
    except Exception:
        y_proba = None
    
    metrics = calculator.calculate_all_metrics(y_test, y_pred, y_proba)
    
    return metrics
