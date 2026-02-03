"""
Model Comparison Module for AI Bug Predictor.

Compares multiple models across datasets and generates comparison reports.

Author: AI Bug Predictor Research Team
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .metrics import MetricsCalculator, evaluate_model

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ModelComparison:
    """
    Compare multiple defect prediction models.
    
    Provides functionality to:
    - Evaluate multiple models on the same dataset
    - Compare models across different datasets
    - Generate comparison tables and rankings
    """
    
    def __init__(self):
        """Initialize model comparison."""
        self.results: List[Dict] = []
        self.metrics_calculator = MetricsCalculator()
        
    def add_result(
        self,
        model_name: str,
        dataset_name: str,
        metrics: Dict[str, float],
        metadata: Optional[Dict] = None
    ):
        """
        Add a model evaluation result.
        
        Args:
            model_name: Name of the model
            dataset_name: Name of the dataset
            metrics: Dictionary of metric values
            metadata: Additional metadata (training time, etc.)
        """
        result = {
            'model': model_name,
            'dataset': dataset_name,
            **metrics
        }
        
        if metadata:
            result.update(metadata)
        
        self.results.append(result)
        
    def evaluate_models(
        self,
        models: Dict[str, Any],
        X_test: np.ndarray,
        y_test: np.ndarray,
        dataset_name: str = 'test'
    ):
        """
        Evaluate multiple models on a dataset.
        
        Args:
            models: Dictionary of {name: model} pairs
            X_test: Test features
            y_test: Test labels
            dataset_name: Name of the dataset
        """
        logger.info(f"Evaluating {len(models)} models on {dataset_name}")
        
        for model_name, model in models.items():
            try:
                metrics = evaluate_model(model, X_test, y_test)
                self.add_result(model_name, dataset_name, metrics)
                
                logger.info(
                    f"{model_name}: accuracy={metrics['accuracy']:.4f}, "
                    f"f1={metrics['f1']:.4f}, roc_auc={metrics.get('roc_auc', 0):.4f}"
                )
            except Exception as e:
                logger.error(f"Failed to evaluate {model_name}: {e}")
    
    def get_results_dataframe(self) -> pd.DataFrame:
        """
        Get results as a pandas DataFrame.
        
        Returns:
            DataFrame with all results
        """
        if not self.results:
            return pd.DataFrame()
        
        return pd.DataFrame(self.results)
    
    def get_summary_table(
        self,
        metrics: Optional[List[str]] = None,
        sort_by: str = 'f1',
        ascending: bool = False
    ) -> pd.DataFrame:
        """
        Get summary comparison table.
        
        Args:
            metrics: List of metrics to include (None = key metrics)
            sort_by: Metric to sort by
            ascending: Sort order
            
        Returns:
            Summary DataFrame
        """
        df = self.get_results_dataframe()
        
        if df.empty:
            return df
        
        if metrics is None:
            metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        
        # Select relevant columns
        cols = ['model', 'dataset'] + [m for m in metrics if m in df.columns]
        summary = df[cols].copy()
        
        # Sort by specified metric
        if sort_by in summary.columns:
            summary = summary.sort_values(sort_by, ascending=ascending)
        
        return summary
    
    def rank_models(
        self,
        metric: str = 'f1',
        dataset: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Rank models by a specific metric.
        
        Args:
            metric: Metric to rank by
            dataset: Filter by dataset (None = all datasets)
            
        Returns:
            Ranked DataFrame
        """
        df = self.get_results_dataframe()
        
        if df.empty:
            return df
        
        if dataset:
            df = df[df['dataset'] == dataset]
        
        if metric not in df.columns:
            raise ValueError(f"Metric '{metric}' not found in results")
        
        ranked = df.sort_values(metric, ascending=False)
        ranked['rank'] = range(1, len(ranked) + 1)
        
        return ranked[['rank', 'model', 'dataset', metric]]
    
    def get_best_model(
        self,
        metric: str = 'f1',
        dataset: Optional[str] = None
    ) -> Tuple[str, float]:
        """
        Get the best performing model.
        
        Args:
            metric: Metric to use for comparison
            dataset: Filter by dataset
            
        Returns:
            Tuple of (model_name, metric_value)
        """
        ranked = self.rank_models(metric, dataset)
        
        if ranked.empty:
            return None, 0.0
        
        best_row = ranked.iloc[0]
        return best_row['model'], best_row[metric]
    
    def compare_across_datasets(self, metric: str = 'f1') -> pd.DataFrame:
        """
        Compare models across different datasets.
        
        Args:
            metric: Metric to compare
            
        Returns:
            Pivot table with models as rows and datasets as columns
        """
        df = self.get_results_dataframe()
        
        if df.empty or metric not in df.columns:
            return pd.DataFrame()
        
        pivot = df.pivot_table(
            values=metric,
            index='model',
            columns='dataset',
            aggfunc='mean'
        )
        
        # Add average across datasets
        pivot['average'] = pivot.mean(axis=1)
        pivot = pivot.sort_values('average', ascending=False)
        
        return pivot
    
    def export_results(self, filepath: str, format: str = 'csv'):
        """
        Export results to file.
        
        Args:
            filepath: Output file path
            format: Output format ('csv', 'json', 'excel')
        """
        df = self.get_results_dataframe()
        
        if df.empty:
            logger.warning("No results to export")
            return
        
        if format == 'csv':
            df.to_csv(filepath, index=False)
        elif format == 'json':
            df.to_json(filepath, orient='records', indent=2)
        elif format == 'excel':
            df.to_excel(filepath, index=False)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        logger.info(f"Results exported to {filepath}")
    
    def generate_report(self) -> str:
        """
        Generate a text report of the comparison.
        
        Returns:
            Formatted report string
        """
        report_lines = []
        report_lines.append("=" * 80)
        report_lines.append("MODEL COMPARISON REPORT")
        report_lines.append("=" * 80)
        report_lines.append("")
        
        # Summary table
        summary = self.get_summary_table()
        if not summary.empty:
            report_lines.append("Summary Table:")
            report_lines.append(summary.to_string(index=False))
            report_lines.append("")
        
        # Best models per metric
        key_metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        report_lines.append("Best Models per Metric:")
        for metric in key_metrics:
            try:
                model_name, value = self.get_best_model(metric)
                if model_name:
                    report_lines.append(f"  {metric:15s}: {model_name:20s} ({value:.4f})")
            except Exception:
                pass
        
        report_lines.append("")
        report_lines.append("=" * 80)
        
        return "\n".join(report_lines)


def compare_models(
    models: Dict[str, Any],
    X_test: np.ndarray,
    y_test: np.ndarray,
    dataset_name: str = 'test'
) -> ModelComparison:
    """
    Convenience function to compare multiple models.
    
    Args:
        models: Dictionary of models
        X_test: Test features
        y_test: Test labels
        dataset_name: Name of the dataset
        
    Returns:
        ModelComparison object with results
    """
    comparison = ModelComparison()
    comparison.evaluate_models(models, X_test, y_test, dataset_name)
    return comparison
