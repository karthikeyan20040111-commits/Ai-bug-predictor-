"""
Data Loader Module for AI Bug Predictor.

Handles loading of various defect prediction datasets including:
- PROMISE datasets (KC1, JM1, CM1, KC2, PC1)
- NASA MDP datasets
- Custom CSV/JSON formats

Author: AI Bug Predictor Research Team
"""

import os
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetLoader:
    """
    Unified dataset loader for software defect prediction datasets.
    
    Supports multiple formats and provides validation, cleaning,
    and standardization of loaded data.
    
    Attributes:
        data_dir: Root directory containing datasets
        supported_formats: List of supported file extensions
    """
    
    # Standard column mappings for different dataset formats
    PROMISE_COLUMNS = {
        'defects': 'defect_label',  # Some datasets use 'defects'
        'defective': 'defect_label',  # Others use 'defective'
        'bug': 'defect_label',
        'bugs': 'defect_label',
        'label': 'defect_label',
        'class': 'defect_label',
    }
    
    # Known feature columns in PROMISE datasets
    PROMISE_FEATURE_COLUMNS = [
        'loc', 'v(g)', 'ev(g)', 'iv(g)', 'n', 'v', 'l', 'd', 'i', 'e',
        'b', 't', 'lOCode', 'lOComment', 'lOBlank', 'locCodeAndComment',
        'uniq_Op', 'uniq_Opnd', 'total_Op', 'total_Opnd', 'branchCount'
    ]
    
    def __init__(self, data_dir: str = "data/raw"):
        """
        Initialize the dataset loader.
        
        Args:
            data_dir: Path to the directory containing raw datasets
        """
        self.data_dir = Path(data_dir)
        self.supported_formats = ['.csv', '.json', '.arff']
        
    def load_dataset(
        self,
        filename: str,
        label_column: Optional[str] = None,
        feature_columns: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
        """
        Load a dataset from file.
        
        Args:
            filename: Name of the file to load (relative to data_dir)
            label_column: Name of the column containing defect labels
            feature_columns: List of columns to use as features (None = all except label)
            
        Returns:
            Tuple of (full dataframe, feature array, label array)
            
        Raises:
            FileNotFoundError: If the specified file doesn't exist
            ValueError: If the file format is not supported
        """
        filepath = self.data_dir / filename
        
        if not filepath.exists():
            raise FileNotFoundError(f"Dataset not found: {filepath}")
            
        ext = filepath.suffix.lower()
        if ext not in self.supported_formats:
            raise ValueError(f"Unsupported format: {ext}. Supported: {self.supported_formats}")
        
        # Load based on format
        if ext == '.csv':
            df = self._load_csv(filepath)
        elif ext == '.json':
            df = self._load_json(filepath)
        elif ext == '.arff':
            df = self._load_arff(filepath)
        else:
            raise ValueError(f"Unsupported format: {ext}")
        
        logger.info(f"Loaded dataset: {filename} with shape {df.shape}")
        
        # Standardize column names
        df = self._standardize_columns(df)
        
        # Identify label column
        label_col = self._identify_label_column(df, label_column)
        
        # Extract features and labels
        X, y = self._extract_features_labels(df, label_col, feature_columns)
        
        logger.info(f"Features shape: {X.shape}, Labels shape: {y.shape}")
        logger.info(f"Class distribution: {np.bincount(y.astype(int))}")
        
        return df, X, y
    
    def _load_csv(self, filepath: Path) -> pd.DataFrame:
        """Load a CSV file with automatic delimiter detection."""
        try:
            # Try comma first
            df = pd.read_csv(filepath)
        except Exception:
            # Try semicolon
            df = pd.read_csv(filepath, sep=';')
        
        return df
    
    def _load_json(self, filepath: Path) -> pd.DataFrame:
        """Load a JSON file (records or columnar format)."""
        with open(filepath, 'r') as f:
            data = json.load(f)
        
        if isinstance(data, list):
            return pd.DataFrame(data)
        elif isinstance(data, dict):
            return pd.DataFrame(data)
        else:
            raise ValueError("JSON format not recognized")
    
    def _load_arff(self, filepath: Path) -> pd.DataFrame:
        """
        Load an ARFF file (Weka format).
        
        This is a simplified ARFF parser for PROMISE datasets.
        """
        data_started = False
        columns = []
        rows = []
        
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                
                if not line or line.startswith('%'):
                    continue
                    
                if line.lower().startswith('@attribute'):
                    parts = line.split()
                    col_name = parts[1].strip("'\"")
                    columns.append(col_name)
                    
                elif line.lower().startswith('@data'):
                    data_started = True
                    
                elif data_started:
                    values = line.split(',')
                    # Handle missing values
                    values = [None if v.strip() == '?' else v.strip() for v in values]
                    rows.append(values)
        
        df = pd.DataFrame(rows, columns=columns)
        
        # Convert numeric columns
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass
        
        return df
    
    def _standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names to lowercase and handle common mappings."""
        # Convert to lowercase
        df.columns = df.columns.str.lower().str.strip()
        
        # Apply standard mappings for label column
        for old_name, new_name in self.PROMISE_COLUMNS.items():
            if old_name in df.columns and new_name not in df.columns:
                df = df.rename(columns={old_name: new_name})
                
        return df
    
    def _identify_label_column(
        self, 
        df: pd.DataFrame, 
        label_column: Optional[str] = None
    ) -> str:
        """
        Identify the label column in the dataset.
        
        Args:
            df: The loaded dataframe
            label_column: Specified label column name (optional)
            
        Returns:
            Name of the label column
            
        Raises:
            ValueError: If no label column can be identified
        """
        if label_column and label_column.lower() in df.columns:
            return label_column.lower()
        
        # Try standard names
        standard_names = ['defect_label', 'defects', 'defective', 'bug', 
                          'bugs', 'label', 'class', 'target']
        
        for name in standard_names:
            if name in df.columns:
                return name
        
        # Check last column (common convention)
        last_col = df.columns[-1]
        unique_values = df[last_col].nunique()
        if unique_values <= 2:
            logger.warning(f"Using last column '{last_col}' as label (binary values)")
            return last_col
        
        raise ValueError(
            f"Could not identify label column. Available columns: {list(df.columns)}"
        )
    
    def _extract_features_labels(
        self,
        df: pd.DataFrame,
        label_column: str,
        feature_columns: Optional[List[str]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extract feature matrix and label vector from dataframe.
        
        Args:
            df: The loaded dataframe
            label_column: Name of the label column
            feature_columns: Specific columns to use as features
            
        Returns:
            Tuple of (features array, labels array)
        """
        # Extract labels
        y = df[label_column].values
        
        # Convert labels to binary (0/1)
        y = self._binarize_labels(y)
        
        # Extract features
        if feature_columns:
            # Use specified columns
            feature_cols = [c.lower() for c in feature_columns if c.lower() in df.columns]
        else:
            # Use all numeric columns except label
            feature_cols = [c for c in df.columns 
                          if c != label_column and df[c].dtype in ['int64', 'float64']]
        
        X = df[feature_cols].values.astype(np.float64)
        
        # Handle missing values
        X = self._handle_missing_values(X)
        
        return X, y
    
    def _binarize_labels(self, y: np.ndarray) -> np.ndarray:
        """Convert labels to binary format (0 = clean, 1 = defective)."""
        # Handle string labels
        if y.dtype == object:
            y_lower = np.char.lower(y.astype(str))
            # Common positive labels for defective
            positive_labels = ['true', 'yes', 'y', '1', 'defective', 'buggy', 'bug']
            y = np.isin(y_lower, positive_labels).astype(int)
        else:
            # Numeric: anything > 0 is defective
            y = (y > 0).astype(int)
        
        return y
    
    def _handle_missing_values(self, X: np.ndarray) -> np.ndarray:
        """Handle missing values in feature matrix using median imputation."""
        # Replace inf with nan
        X = np.where(np.isinf(X), np.nan, X)
        
        # Impute with column median
        for col_idx in range(X.shape[1]):
            col = X[:, col_idx]
            mask = np.isnan(col)
            if mask.any():
                median_val = np.nanmedian(col)
                X[mask, col_idx] = median_val
                
        return X
    
    def validate_dataset(self, df: pd.DataFrame) -> Dict[str, any]:
        """
        Validate a loaded dataset and return statistics.
        
        Args:
            df: The loaded dataframe
            
        Returns:
            Dictionary containing validation statistics
        """
        stats = {
            'num_samples': len(df),
            'num_features': len(df.columns) - 1,  # Exclude label
            'missing_values': df.isnull().sum().sum(),
            'duplicate_rows': df.duplicated().sum(),
            'columns': list(df.columns),
        }
        
        # Check for label column
        label_col = None
        for col in ['defect_label', 'defects', 'label', 'class']:
            if col in df.columns:
                label_col = col
                break
        
        if label_col:
            stats['label_column'] = label_col
            stats['class_distribution'] = df[label_col].value_counts().to_dict()
            stats['class_imbalance_ratio'] = (
                df[label_col].value_counts().max() / 
                df[label_col].value_counts().min()
            )
        
        return stats
    
    def list_available_datasets(self) -> List[str]:
        """List all available datasets in the data directory."""
        if not self.data_dir.exists():
            return []
        
        datasets = []
        for ext in self.supported_formats:
            datasets.extend([f.name for f in self.data_dir.glob(f'*{ext}')])
        
        return sorted(datasets)
    
    def load_multiple_datasets(
        self,
        filenames: List[str],
        combine: bool = False
    ) -> Union[List[Tuple], Tuple]:
        """
        Load multiple datasets.
        
        Args:
            filenames: List of dataset filenames
            combine: If True, combine all datasets into one
            
        Returns:
            List of (df, X, y) tuples or combined (df, X, y) if combine=True
        """
        results = []
        
        for filename in filenames:
            try:
                result = self.load_dataset(filename)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to load {filename}: {e}")
        
        if combine and results:
            # Combine all dataframes
            dfs = [r[0] for r in results]
            combined_df = pd.concat(dfs, ignore_index=True)
            
            # Re-extract features and labels from combined
            label_col = self._identify_label_column(combined_df)
            X, y = self._extract_features_labels(combined_df, label_col)
            
            return combined_df, X, y
        
        return results


def load_promise_dataset(name: str, data_dir: str = "data/raw") -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Convenience function to load a PROMISE dataset by name.
    
    Args:
        name: Dataset name (e.g., 'kc1', 'jm1', 'cm1')
        data_dir: Directory containing the datasets
        
    Returns:
        Tuple of (dataframe, features, labels)
    """
    loader = DatasetLoader(data_dir)
    
    # Try common extensions
    for ext in ['.csv', '.arff']:
        try:
            return loader.load_dataset(f"{name}{ext}")
        except FileNotFoundError:
            continue
    
    raise FileNotFoundError(f"Dataset '{name}' not found in {data_dir}")
