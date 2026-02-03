# Feature engineering module initialization
"""
Feature engineering for AI Bug Predictor.
Extracts static metrics, token features, and semantic embeddings.
"""

from .static_metrics import StaticMetricsExtractor
from .feature_pipeline import FeaturePipeline, create_feature_pipeline

__all__ = ['StaticMetricsExtractor', 'FeaturePipeline', 'create_feature_pipeline']
