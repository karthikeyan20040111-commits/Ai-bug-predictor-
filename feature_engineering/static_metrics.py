"""
Static Metrics Extractor for AI Bug Predictor.

Extracts and processes static code metrics commonly used in 
software defect prediction (Halstead, McCabe, LOC metrics).

Author: AI Bug Predictor Research Team
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy import stats

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class StaticMetricsExtractor:
    """
    Extract and process static code metrics for defect prediction.
    
    Handles metrics from PROMISE and NASA MDP datasets including:
    - Halstead metrics (volume, difficulty, effort, etc.)
    - McCabe complexity metrics
    - Lines of code metrics
    - Operator/operand counts
    
    Attributes:
        feature_groups: Dictionary mapping group names to feature lists
        selected_features: Currently selected features for extraction
    """
    
    # Standard feature groups in PROMISE/NASA datasets
    HALSTEAD_FEATURES = [
        'n',      # Total operators + operands
        'v',      # Volume
        'l',      # Program length
        'd',      # Difficulty
        'i',      # Intelligence
        'e',      # Effort
        'b',      # Estimated bugs (Halstead)
        't',      # Time to program
    ]
    
    MCCABE_FEATURES = [
        'v(g)',   # Cyclomatic complexity
        'ev(g)',  # Essential complexity
        'iv(g)',  # Design complexity
    ]
    
    LOC_FEATURES = [
        'loc',           # Lines of code
        'locode',        # Lines of code (variant)
        'locomment',     # Lines of comments
        'loblank',       # Blank lines
        'locodeandcomment',  # Code and comment lines
    ]
    
    OPERATOR_FEATURES = [
        'uniq_op',      # Unique operators
        'uniq_opnd',    # Unique operands
        'total_op',     # Total operators
        'total_opnd',   # Total operands
        'branchcount',  # Branch count
    ]
    
    def __init__(self, feature_groups: Optional[List[str]] = None):
        """
        Initialize the static metrics extractor.
        
        Args:
            feature_groups: List of feature group names to use
                           ('halstead', 'mccabe', 'loc', 'operators', 'all')
        """
        self.feature_groups = {
            'halstead': self.HALSTEAD_FEATURES,
            'mccabe': self.MCCABE_FEATURES,
            'loc': self.LOC_FEATURES,
            'operators': self.OPERATOR_FEATURES,
        }
        
        if feature_groups is None or 'all' in feature_groups:
            self.selected_features = self._get_all_features()
        else:
            self.selected_features = []
            for group in feature_groups:
                if group in self.feature_groups:
                    self.selected_features.extend(self.feature_groups[group])
        
        self._feature_stats: Optional[Dict] = None
        
    def _get_all_features(self) -> List[str]:
        """Get all available features."""
        all_features = []
        for features in self.feature_groups.values():
            all_features.extend(features)
        return all_features
    
    def extract_from_dataframe(
        self,
        df: pd.DataFrame,
        feature_columns: Optional[List[str]] = None
    ) -> np.ndarray:
        """
        Extract features from a pandas DataFrame.
        
        Args:
            df: DataFrame containing the dataset
            feature_columns: Specific columns to extract (None = auto-detect)
            
        Returns:
            Feature matrix as numpy array
        """
        # Standardize column names
        df_lower = df.copy()
        df_lower.columns = df_lower.columns.str.lower().str.strip()
        
        if feature_columns:
            # Use specified columns
            cols = [c.lower() for c in feature_columns if c.lower() in df_lower.columns]
        else:
            # Auto-detect numeric feature columns
            cols = self._detect_feature_columns(df_lower)
        
        if not cols:
            raise ValueError("No valid feature columns found in dataframe")
        
        logger.info(f"Extracting {len(cols)} features: {cols[:5]}...")
        
        X = df_lower[cols].values.astype(np.float64)
        
        return X, cols
    
    def _detect_feature_columns(self, df: pd.DataFrame) -> List[str]:
        """
        Auto-detect feature columns from dataframe.
        
        Args:
            df: DataFrame with lowercase column names
            
        Returns:
            List of detected feature column names
        """
        # Exclude known label columns
        label_columns = {'defects', 'defective', 'bug', 'bugs', 'label', 
                        'class', 'target', 'defect_label'}
        
        feature_cols = []
        
        for col in df.columns:
            if col in label_columns:
                continue
            
            # Check if column is numeric
            if df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
                feature_cols.append(col)
        
        return feature_cols
    
    def compute_derived_features(self, X: np.ndarray, feature_names: List[str]) -> Tuple[np.ndarray, List[str]]:
        """
        Compute additional derived features from base metrics.
        
        Args:
            X: Original feature matrix
            feature_names: Names of original features
            
        Returns:
            Extended feature matrix and names
        """
        derived_features = []
        derived_names = []
        
        # Create feature name to index mapping
        name_to_idx = {name.lower(): idx for idx, name in enumerate(feature_names)}
        
        # Compute ratios if base features exist
        if 'loc' in name_to_idx and 'v(g)' in name_to_idx:
            loc_idx = name_to_idx['loc']
            vg_idx = name_to_idx['v(g)']
            
            # Complexity density: cyclomatic complexity per LOC
            loc_safe = np.where(X[:, loc_idx] == 0, 1, X[:, loc_idx])
            complexity_density = X[:, vg_idx] / loc_safe
            derived_features.append(complexity_density)
            derived_names.append('complexity_density')
        
        if 'locomment' in name_to_idx and 'loc' in name_to_idx:
            comment_idx = name_to_idx['locomment']
            loc_idx = name_to_idx['loc']
            
            # Comment ratio
            loc_safe = np.where(X[:, loc_idx] == 0, 1, X[:, loc_idx])
            comment_ratio = X[:, comment_idx] / loc_safe
            derived_features.append(comment_ratio)
            derived_names.append('comment_ratio')
        
        if 'uniq_op' in name_to_idx and 'total_op' in name_to_idx:
            uniq_idx = name_to_idx['uniq_op']
            total_idx = name_to_idx['total_op']
            
            # Operator repetition
            total_safe = np.where(X[:, total_idx] == 0, 1, X[:, total_idx])
            op_repetition = X[:, uniq_idx] / total_safe
            derived_features.append(op_repetition)
            derived_names.append('operator_uniqueness')
        
        if derived_features:
            derived_matrix = np.column_stack(derived_features)
            X_extended = np.hstack([X, derived_matrix])
            extended_names = feature_names + derived_names
            
            logger.info(f"Added {len(derived_names)} derived features")
            return X_extended, extended_names
        
        return X, feature_names
    
    def analyze_feature_importance(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str]
    ) -> pd.DataFrame:
        """
        Analyze feature importance using statistical methods.
        
        Args:
            X: Feature matrix
            y: Label vector
            feature_names: Feature names
            
        Returns:
            DataFrame with feature importance metrics
        """
        results = []
        
        for idx, name in enumerate(feature_names):
            feature = X[:, idx]
            
            # Separate by class
            class_0 = feature[y == 0]
            class_1 = feature[y == 1]
            
            # Point-biserial correlation with label
            try:
                corr, p_value = stats.pointbiserialr(y, feature)
            except Exception:
                corr, p_value = 0.0, 1.0
            
            # Mann-Whitney U test
            try:
                _, mw_pvalue = stats.mannwhitneyu(class_0, class_1, alternative='two-sided')
            except Exception:
                mw_pvalue = 1.0
            
            # Effect size (Cohen's d)
            pooled_std = np.sqrt((np.var(class_0) + np.var(class_1)) / 2)
            if pooled_std > 0:
                cohens_d = (np.mean(class_1) - np.mean(class_0)) / pooled_std
            else:
                cohens_d = 0.0
            
            results.append({
                'feature': name,
                'correlation': corr,
                'p_value': p_value,
                'mann_whitney_p': mw_pvalue,
                'cohens_d': cohens_d,
                'mean_clean': np.mean(class_0),
                'mean_defective': np.mean(class_1),
            })
        
        df = pd.DataFrame(results)
        df = df.sort_values('correlation', key=abs, ascending=False)
        
        return df
    
    def select_top_features(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str],
        n_features: int = 10,
        method: str = 'correlation'
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Select top N most important features.
        
        Args:
            X: Feature matrix
            y: Label vector
            feature_names: Feature names
            n_features: Number of features to select
            method: Selection method ('correlation', 'mutual_info')
            
        Returns:
            Reduced feature matrix and selected feature names
        """
        importance_df = self.analyze_feature_importance(X, y, feature_names)
        
        # Select top features by absolute correlation
        top_features = importance_df.head(n_features)['feature'].tolist()
        
        # Get indices
        indices = [feature_names.index(f) for f in top_features if f in feature_names]
        
        X_selected = X[:, indices]
        selected_names = [feature_names[i] for i in indices]
        
        logger.info(f"Selected {len(selected_names)} features: {selected_names}")
        
        return X_selected, selected_names


class FeatureCorrelationAnalyzer:
    """
    Analyze correlations between features and handle multicollinearity.
    """
    
    def __init__(self, threshold: float = 0.9):
        """
        Initialize correlation analyzer.
        
        Args:
            threshold: Correlation threshold for identifying highly correlated pairs
        """
        self.threshold = threshold
        self.correlation_matrix: Optional[np.ndarray] = None
        
    def fit(self, X: np.ndarray, feature_names: Optional[List[str]] = None):
        """
        Compute correlation matrix.
        
        Args:
            X: Feature matrix
            feature_names: Optional feature names
        """
        self.correlation_matrix = np.corrcoef(X.T)
        self.feature_names = feature_names or [f"f{i}" for i in range(X.shape[1])]
        return self
    
    def get_highly_correlated_pairs(self) -> List[Tuple[str, str, float]]:
        """
        Find pairs of features with correlation above threshold.
        
        Returns:
            List of (feature1, feature2, correlation) tuples
        """
        if self.correlation_matrix is None:
            raise RuntimeError("Must call fit() first")
        
        n_features = len(self.feature_names)
        pairs = []
        
        for i in range(n_features):
            for j in range(i + 1, n_features):
                corr = abs(self.correlation_matrix[i, j])
                if corr >= self.threshold:
                    pairs.append((
                        self.feature_names[i],
                        self.feature_names[j],
                        self.correlation_matrix[i, j]
                    ))
        
        return sorted(pairs, key=lambda x: abs(x[2]), reverse=True)
    
    def remove_correlated_features(
        self,
        X: np.ndarray,
        y: np.ndarray,
        feature_names: List[str]
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Remove highly correlated features, keeping the more predictive one.
        
        Args:
            X: Feature matrix
            y: Label vector
            feature_names: Feature names
            
        Returns:
            Reduced feature matrix and remaining feature names
        """
        self.fit(X, feature_names)
        pairs = self.get_highly_correlated_pairs()
        
        # For each correlated pair, remove the less predictive feature
        features_to_remove = set()
        
        for f1, f2, _ in pairs:
            if f1 in features_to_remove or f2 in features_to_remove:
                continue
            
            idx1 = feature_names.index(f1)
            idx2 = feature_names.index(f2)
            
            # Compute correlation with target
            corr1 = abs(np.corrcoef(X[:, idx1], y)[0, 1])
            corr2 = abs(np.corrcoef(X[:, idx2], y)[0, 1])
            
            # Remove the less predictive one
            if corr1 >= corr2:
                features_to_remove.add(f2)
            else:
                features_to_remove.add(f1)
        
        # Filter features
        remaining_indices = [
            i for i, name in enumerate(feature_names)
            if name not in features_to_remove
        ]
        
        X_reduced = X[:, remaining_indices]
        remaining_names = [feature_names[i] for i in remaining_indices]
        
        logger.info(f"Removed {len(features_to_remove)} correlated features")
        
        return X_reduced, remaining_names
