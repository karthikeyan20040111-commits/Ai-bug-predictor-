"""
Feature Pipeline Module for AI Bug Predictor.

Unified feature extraction pipeline combining multiple feature types
into a single, modular interface.

Author: AI Bug Predictor Research Team
"""

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from .static_metrics import StaticMetricsExtractor, FeatureCorrelationAnalyzer
from .semantic_embeddings import CodeBERTEmbedder, SimpleCodeEmbedder, create_embedder

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeaturePipeline:
    """
    Unified feature extraction pipeline for defect prediction.
    
    Combines multiple feature extraction strategies:
    - Static code metrics (from PROMISE/NASA datasets)
    - Token-level features (n-grams, frequency)
    - Semantic embeddings (CodeBERT or simpler alternatives)
    
    Attributes:
        feature_types: List of feature types to extract
        config: Configuration dictionary for each feature type
    """
    
    SUPPORTED_FEATURE_TYPES = [
        'static',       # Static code metrics
        'token',        # Token-level features (n-grams)
        'semantic',     # Semantic embeddings (CodeBERT)
        'derived',      # Derived/computed features
    ]
    
    def __init__(
        self,
        feature_types: Optional[List[str]] = None,
        config: Optional[Dict[str, Any]] = None
    ):
        """
        Initialize the feature pipeline.
        
        Args:
            feature_types: List of feature types to use
            config: Configuration for each feature type
        """
        if feature_types is None:
            feature_types = ['static']  # Default to static metrics only
        
        for ft in feature_types:
            if ft not in self.SUPPORTED_FEATURE_TYPES:
                raise ValueError(f"Unsupported feature type: {ft}")
        
        self.feature_types = feature_types
        self.config = config or {}
        
        # Initialize extractors
        self._extractors: Dict[str, Any] = {}
        self._feature_names: List[str] = []
        self._fitted = False
        
        self._init_extractors()
    
    def _init_extractors(self):
        """Initialize feature extractors based on config."""
        if 'static' in self.feature_types:
            static_config = self.config.get('static', {})
            self._extractors['static'] = StaticMetricsExtractor(
                feature_groups=static_config.get('feature_groups')
            )
        
        if 'token' in self.feature_types:
            token_config = self.config.get('token', {})
            self._extractors['token'] = TokenFeatureExtractor(
                ngram_range=token_config.get('ngram_range', (1, 2)),
                max_features=token_config.get('max_features', 500)
            )
        
        if 'semantic' in self.feature_types:
            semantic_config = self.config.get('semantic', {})
            method = semantic_config.get('method', 'simple')  # Default to simple for speed
            self._extractors['semantic'] = create_embedder(method, **semantic_config)
    
    def fit(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        code_column: Optional[str] = None,
        y: Optional[np.ndarray] = None
    ) -> 'FeaturePipeline':
        """
        Fit the pipeline on training data.
        
        Args:
            data: DataFrame or feature matrix
            code_column: Column containing source code (for semantic features)
            y: Labels (optional, for feature selection)
            
        Returns:
            self for method chaining
        """
        self._feature_names = []
        
        if isinstance(data, pd.DataFrame):
            # Extract static metrics from dataframe
            if 'static' in self._extractors:
                extractor = self._extractors['static']
                X_static, static_names = extractor.extract_from_dataframe(data)
                self._feature_names.extend([f"static_{n}" for n in static_names])
            
            # Fit token features on code column
            if 'token' in self._extractors and code_column and code_column in data.columns:
                code_snippets = data[code_column].fillna('').tolist()
                self._extractors['token'].fit(code_snippets)
            
            # Fit semantic embedder on code column
            if 'semantic' in self._extractors and code_column and code_column in data.columns:
                code_snippets = data[code_column].fillna('').tolist()
                if hasattr(self._extractors['semantic'], 'fit'):
                    self._extractors['semantic'].fit(code_snippets)
        
        self._fitted = True
        logger.info(f"Pipeline fitted with {len(self._feature_names)} features")
        
        return self
    
    def transform(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        code_column: Optional[str] = None
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Transform data to feature matrix.
        
        Args:
            data: DataFrame or feature matrix
            code_column: Column containing source code
            
        Returns:
            Feature matrix and feature names
        """
        feature_matrices = []
        feature_names = []
        
        if isinstance(data, pd.DataFrame):
            # Static metrics
            if 'static' in self._extractors:
                extractor = self._extractors['static']
                X_static, static_names = extractor.extract_from_dataframe(data)
                feature_matrices.append(X_static)
                feature_names.extend([f"static_{n}" for n in static_names])
            
            # Token features
            if 'token' in self._extractors and code_column and code_column in data.columns:
                code_snippets = data[code_column].fillna('').tolist()
                X_token = self._extractors['token'].transform(code_snippets)
                feature_matrices.append(X_token)
                n_token_features = X_token.shape[1]
                feature_names.extend([f"token_{i}" for i in range(n_token_features)])
            
            # Semantic embeddings
            if 'semantic' in self._extractors and code_column and code_column in data.columns:
                code_snippets = data[code_column].fillna('').tolist()
                embedder = self._extractors['semantic']
                
                if hasattr(embedder, 'transform'):
                    X_semantic = embedder.transform(code_snippets)
                elif hasattr(embedder, 'embed_code'):
                    X_semantic = embedder.embed_code(code_snippets)
                else:
                    raise ValueError("Embedder has no transform or embed_code method")
                
                feature_matrices.append(X_semantic)
                n_semantic = X_semantic.shape[1]
                feature_names.extend([f"semantic_{i}" for i in range(n_semantic)])
        
        elif isinstance(data, np.ndarray):
            # Direct feature matrix
            feature_matrices.append(data)
            if not feature_names:
                feature_names = [f"f_{i}" for i in range(data.shape[1])]
        
        # Combine all feature matrices
        if feature_matrices:
            X = np.hstack(feature_matrices)
        else:
            raise ValueError("No features extracted")
        
        return X, feature_names
    
    def fit_transform(
        self,
        data: Union[pd.DataFrame, np.ndarray],
        code_column: Optional[str] = None,
        y: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, List[str]]:
        """Fit and transform in one step."""
        self.fit(data, code_column, y)
        return self.transform(data, code_column)
    
    def get_feature_names(self) -> List[str]:
        """Get the names of all extracted features."""
        return self._feature_names.copy()


class TokenFeatureExtractor:
    """
    Extract token-level features from source code.
    
    Uses n-gram analysis and frequency counting for code tokens.
    """
    
    def __init__(
        self,
        ngram_range: Tuple[int, int] = (1, 2),
        max_features: int = 500,
        lowercase: bool = True
    ):
        """
        Initialize token feature extractor.
        
        Args:
            ngram_range: Range of n-gram sizes (min, max)
            max_features: Maximum number of features
            lowercase: Whether to lowercase tokens
        """
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.lowercase = lowercase
        
        self._vectorizer = None
        self._fitted = False
    
    def fit(self, code_snippets: List[str]) -> 'TokenFeatureExtractor':
        """
        Fit the token extractor on code snippets.
        
        Args:
            code_snippets: List of source code strings
            
        Returns:
            self for method chaining
        """
        from sklearn.feature_extraction.text import TfidfVectorizer
        
        # Custom tokenizer for code
        self._vectorizer = TfidfVectorizer(
            tokenizer=self._code_tokenizer,
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            lowercase=self.lowercase,
            token_pattern=None  # Use custom tokenizer
        )
        
        self._vectorizer.fit(code_snippets)
        self._fitted = True
        
        logger.info(f"Fitted token extractor with {len(self._vectorizer.vocabulary_)} features")
        
        return self
    
    def transform(self, code_snippets: List[str]) -> np.ndarray:
        """
        Transform code snippets to token features.
        
        Args:
            code_snippets: List of source code strings
            
        Returns:
            Feature matrix
        """
        if not self._fitted:
            raise RuntimeError("TokenFeatureExtractor must be fitted first")
        
        X = self._vectorizer.transform(code_snippets)
        return X.toarray()
    
    def fit_transform(self, code_snippets: List[str]) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(code_snippets).transform(code_snippets)
    
    def _code_tokenizer(self, code: str) -> List[str]:
        """
        Tokenize source code.
        
        Args:
            code: Source code string
            
        Returns:
            List of tokens
        """
        import re
        
        # Pattern for code tokens: identifiers, numbers, operators
        pattern = r'[a-zA-Z_][a-zA-Z0-9_]*|[0-9]+\.?[0-9]*|[+\-*/=<>!&|^~%]+|[(){}\[\];,.]'
        
        tokens = re.findall(pattern, code)
        
        if self.lowercase:
            tokens = [t.lower() for t in tokens]
        
        return tokens
    
    def get_feature_names(self) -> List[str]:
        """Get feature names (n-grams)."""
        if not self._fitted:
            return []
        return self._vectorizer.get_feature_names_out().tolist()


def create_feature_pipeline(
    feature_types: List[str] = None,
    static_groups: List[str] = None,
    semantic_method: str = 'simple',
    **kwargs
) -> FeaturePipeline:
    """
    Factory function to create a configured feature pipeline.
    
    Args:
        feature_types: List of feature types to use
        static_groups: Groups of static metrics to include
        semantic_method: Method for semantic embeddings
        **kwargs: Additional configuration
        
    Returns:
        Configured FeaturePipeline instance
    """
    if feature_types is None:
        feature_types = ['static']
    
    config = {
        'static': {
            'feature_groups': static_groups
        },
        'semantic': {
            'method': semantic_method
        }
    }
    config.update(kwargs)
    
    return FeaturePipeline(feature_types=feature_types, config=config)
