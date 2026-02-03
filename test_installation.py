"""
Simple test to validate the AI Bug Predictor installation.

Run this to verify all components are working.
"""

import sys

try:
    print("Testing imports...")
    
    # Test preprocessing
    from preprocessing import DatasetLoader, FeatureNormalizer, DataSplitter
    print("✓ Preprocessing module")
    
    # Test feature engineering
    from feature_engineering import StaticMetricsExtractor, FeaturePipeline
    print("✓ Feature engineering module")
    
    # Test models
    from models import LogisticRegressionModel, RandomForestModel, SVMModel, ModelTrainer
    print("✓ Models module")
    
    # Test evaluation
    from evaluation import MetricsCalculator, ModelComparison
    print("✓ Evaluation module")
    
    # Test experiments
    from experiments import ExperimentConfig, ExperimentRunner
    print("✓ Experiments module")
    
    print("\n" + "="*60)
    print("ALL TESTS PASSED!")
    print("="*60)
    print("\nThe AI Bug Predictor is ready to use.")
    print("\nNext steps:")
    print("1. Download datasets to data/raw/")
    print("2. Run: python main.py --mode list-datasets")
    print("3. Run: python main.py --dataset <dataset>.csv")
    
except ImportError as e:
    print(f"\n✗ Import error: {e}")
    print("\nPlease install dependencies:")
    print("  pip install -r requirements.txt")
    sys.exit(1)
except Exception as e:
    print(f"\n✗ Error: {e}")
    sys.exit(1)
