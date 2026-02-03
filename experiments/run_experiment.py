"""
Experiment Runner for AI Bug Predictor.

Orchestrates the entire experimental pipeline from data loading to evaluation.

Author: AI Bug Predictor Research Team
"""

import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from preprocessing import DatasetLoader, FeatureNormalizer, DataSplitter
from feature_engineering import FeaturePipeline, create_feature_pipeline
from models import ModelTrainer
from evaluation import MetricsCalculator, ModelComparison
from .config import ExperimentConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ExperimentRunner:
    """
    Run complete defect prediction experiments.
    
    Handles:
    - Data loading and preprocessing
    - Feature extraction
    - Model training
    - Evaluation and comparison
    - Results saving
    """
    
    def __init__(self, config: ExperimentConfig):
        """
        Initialize experiment runner.
        
        Args:
            config: Experiment configuration
        """
        self.config = config
        config.validate()
        
        # Set random seed
        np.random.seed(config.random_seed)
        
        # Create output directory
        self.output_dir = Path(config.output_dir) / config.name
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.data_loader = DatasetLoader(data_dir=config.data_dir)
        self.trainer = ModelTrainer(
            random_state=config.random_seed,
            handle_imbalance=config.preprocessing.get('handle_imbalance'),
            n_cv_folds=config.training.get('n_cv_folds', 5)
        )
        self.comparison = ModelComparison()
        
        self.experiment_log: List[str] = []
        
    def log(self, message: str):
        """Log a message."""
        logger.info(message)
        self.experiment_log.append(f"{time.strftime('%Y-%m-%d %H:%M:%S')} - {message}")
    
    def run(self) -> Dict[str, Any]:
        """
        Run the complete experiment.
        
        Returns:
            Dictionary with experiment results
        """
        self.log(f"Starting experiment: {self.config.name}")
        self.log(f"Random seed: {self.config.random_seed}")
        
        start_time = time.time()
        
        results = {
            'config': self.config.to_dict(),
            'datasets': {},
            'models': {},
            'comparison': None,
            'execution_time': 0.0
        }
        
        # Process each dataset
        for dataset_name in self.config.datasets:
            self.log(f"\n{'='*60}")
            self.log(f"Processing dataset: {dataset_name}")
            self.log(f"{'='*60}")
            
            try:
                dataset_results = self._run_on_dataset(dataset_name)
                results['datasets'][dataset_name] = dataset_results
            except Exception as e:
                self.log(f"ERROR processing {dataset_name}: {e}")
                logger.exception(e)
        
        # Generate comparison report
        self.log("\nGenerating comparison report...")
        results['comparison'] = self.comparison.get_results_dataframe().to_dict('records')
        
        # Save results
        execution_time = time.time() - start_time
        results['execution_time'] = execution_time
        
        self._save_results(results)
        
        self.log(f"\nExperiment completed in {execution_time:.2f}s")
        self.log(f"Results saved to: {self.output_dir}")
        
        return results
    
    def _run_on_dataset(self, dataset_name: str) -> Dict[str, Any]:
        """
        Run experiment on a single dataset.
        
        Args:
            dataset_name: Name of the dataset file
            
        Returns:
            Dictionary with dataset results
        """
        # Load data
        self.log(f"Loading dataset: {dataset_name}")
        df, X, y = self.data_loader.load_dataset(dataset_name)
        
        self.log(f"Dataset shape: {X.shape}, Class distribution: {np.bincount(y)}")
        
        # Split data
        self.log("Splitting data...")
        splitter = DataSplitter(
            train_ratio=self.config.train_ratio,
            val_ratio=self.config.val_ratio,
            test_ratio=self.config.test_ratio,
            random_state=self.config.random_seed
        )
        splits = splitter.split(X, y, stratify=True)
        
        X_train, y_train = splits['train']
        X_val, y_val = splits['val']
        X_test, y_test = splits['test']
        
        # Normalize features
        normalization_method = self.config.preprocessing.get('normalization', 'standard')
        self.log(f"Normalizing features with {normalization_method}...")
        
        normalizer = FeatureNormalizer(method=normalization_method)
        X_train_norm = normalizer.fit_transform(X_train)
        X_val_norm = normalizer.transform(X_val)
        X_test_norm = normalizer.transform(X_test)
        
        # Train models
        self.log(f"Training {len(self.config.models)} models...")
        
        trained_models = {}
        for model_type in self.config.models:
            self.log(f"  Training {model_type}...")
            try:
                model = self.trainer.train_model(
                    model_type,
                    X_train_norm,
                    y_train,
                    X_val_norm,
                    y_val
                )
                trained_models[model_type] = model
            except Exception as e:
                self.log(f"  ERROR training {model_type}: {e}")
        
        # Evaluate models
        self.log("Evaluating models...")
        self.comparison.evaluate_models(
            trained_models,
            X_test_norm,
            y_test,
            dataset_name=dataset_name
        )
        
        # Cross-validation (if enabled)
        cv_results = {}
        if self.config.training.get('cross_validation', False):
            self.log("Performing cross-validation...")
            X_full = normalizer.fit_transform(X)
            
            for model_type in self.config.models:
                try:
                    cv_result = self.trainer.cross_validate(model_type, X_full, y)
                    cv_results[model_type] = cv_result
                except Exception as e:
                    self.log(f"  ERROR in CV for {model_type}: {e}")
        
        return {
            'dataset_name': dataset_name,
            'data_shape': X.shape,
            'class_distribution': np.bincount(y).tolist(),
            'models_trained': list(trained_models.keys()),
            'cross_validation': cv_results
        }
    
    def _save_results(self, results: Dict[str, Any]):
        """Save experiment results."""
        # Save config
        self.config.save(self.output_dir / "config.yaml")
        
        # Save comparison results
        comparison_df = self.comparison.get_results_dataframe()
        if not comparison_df.empty:
            comparison_df.to_csv(self.output_dir / "comparison.csv", index=False)
            
            # Save summary table
            summary = self.comparison.get_summary_table()
            summary.to_csv(self.output_dir / "summary.csv", index=False)
        
        # Save text report
        report = self.comparison.generate_report()
        with open(self.output_dir / "report.txt", 'w') as f:
            f.write(report)
        
        # Save experiment log
        with open(self.output_dir / "experiment.log", 'w') as f:
            f.write("\n".join(self.experiment_log))
        
        self.log("All results saved successfully")


def run_experiment(config: ExperimentConfig) -> Dict[str, Any]:
    """
    Convenience function to run an experiment.
    
    Args:
        config: Experiment configuration
        
    Returns:
        Experiment results
    """
    runner = ExperimentRunner(config)
    return runner.run()
