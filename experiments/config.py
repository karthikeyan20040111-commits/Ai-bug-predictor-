"""
Experiment Configuration for AI Bug Predictor.

Manages experiment settings and configurations.

Author: AI Bug Predictor Research Team
"""

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import yaml

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ExperimentConfig:
    """
    Configuration for a defect prediction experiment.
    
    Attributes:
        name: Experiment name
        description: Experiment description
        random_seed: Random seed for reproducibility
        datasets: List of dataset filenames
        models: List of model types to train
        feature_types: Types of features to use
        preprocessing: Preprocessing settings
        training: Training settings
        evaluation: Evaluation settings
    """
    
    name: str = "default_experiment"
    description: str = "Software defect prediction experiment"
    random_seed: int = 42
    
    # Data settings
    datasets: List[str] = field(default_factory=lambda: ["kc1.csv"])
    data_dir: str = "data/raw"
    
    # Model settings
    models: List[str] = field(default_factory=lambda: ["lr", "rf", "svm"])
    
    # Feature settings
    feature_types: List[str] = field(default_factory=lambda: ["static"])
    feature_selection: Optional[Dict[str, Any]] = None
    
    # Preprocessing settings
    preprocessing: Dict[str, Any] = field(default_factory=lambda: {
        "normalization": "standard",
        "outlier_handling": "clip",
        "handle_imbalance": "smote",
    })
    
    # Split settings
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    
    # Training settings
    training: Dict[str, Any] = field(default_factory=lambda: {
        "cross_validation": True,
        "n_cv_folds": 5,
        "hyperparameter_tuning": False,
    })
    
    # Evaluation settings
    evaluation: Dict[str, Any] = field(default_factory=lambda: {
        "metrics": ["accuracy", "precision", "recall", "f1", "roc_auc"],
        "save_predictions": True,
        "save_models": True,
    })
    
    # Output settings
    output_dir: str = "experiments/results"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return {
            'name': self.name,
            'description': self.description,
            'random_seed': self.random_seed,
            'datasets': self.datasets,
            'data_dir': self.data_dir,
            'models': self.models,
            'feature_types': self.feature_types,
            'feature_selection': self.feature_selection,
            'preprocessing': self.preprocessing,
            'train_ratio': self.train_ratio,
            'val_ratio': self.val_ratio,
            'test_ratio': self.test_ratio,
            'training': self.training,
            'evaluation': self.evaluation,
            'output_dir': self.output_dir,
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ExperimentConfig':
        """Create config from dictionary."""
        return cls(**config_dict)
    
    def save(self, filepath: str):
        """Save configuration to YAML file."""
        with open(filepath, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
        logger.info(f"Config saved to {filepath}")
    
    @classmethod
    def load(cls, filepath: str) -> 'ExperimentConfig':
        """Load configuration from YAML file."""
        with open(filepath, 'r') as f:
            config_dict = yaml.safe_load(f)
        logger.info(f"Config loaded from {filepath}")
        return cls.from_dict(config_dict)
    
    def validate(self) -> bool:
        """Validate configuration settings."""
        # Check split ratios sum to 1
        total_ratio = self.train_ratio + self.val_ratio + self.test_ratio
        if not (0.99 <= total_ratio <= 1.01):
            raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio}")
        
        # Check model types
        valid_models = ['lr', 'rf', 'svm', 'mlp', 'codebert']
        for model in self.models:
            if model not in valid_models:
                logger.warning(f"Unknown model type: {model}")
        
        # Check feature types
        valid_features = ['static', 'token', 'semantic', 'derived']
        for ft in self.feature_types:
            if ft not in valid_features:
                logger.warning(f"Unknown feature type: {ft}")
        
        return True


def create_default_config() -> ExperimentConfig:
    """Create a default experiment configuration."""
    return ExperimentConfig(
        name="baseline_experiment",
        description="Baseline defect prediction with traditional ML models",
        datasets=["kc1.csv", "jm1.csv", "cm1.csv"],
        models=["lr", "rf", "svm"],
        feature_types=["static"],
    )
