"""
Semantic Embeddings Module for AI Bug Predictor.

Generates semantic code embeddings using pre-trained models like CodeBERT.
Used for deep learning-based defect prediction.

Author: AI Bug Predictor Research Team
"""

import logging
import os
from typing import Dict, List, Optional, Union

import numpy as np
import torch
from tqdm import tqdm

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CodeBERTEmbedder:
    """
    Generate code embeddings using CodeBERT.
    
    Uses the microsoft/codebert-base model from HuggingFace
    to create semantic representations of source code.
    
    Attributes:
        model_name: Name of the pre-trained model
        max_length: Maximum sequence length for tokenization
        device: Device to run inference on (cuda/cpu)
    """
    
    def __init__(
        self,
        model_name: str = "microsoft/codebert-base",
        max_length: int = 512,
        device: Optional[str] = None,
        cache_dir: Optional[str] = None
    ):
        """
        Initialize the CodeBERT embedder.
        
        Args:
            model_name: HuggingFace model name
            max_length: Maximum token sequence length
            device: Device for inference ('cuda', 'cpu', or None for auto)
            cache_dir: Directory to cache downloaded models
        """
        self.model_name = model_name
        self.max_length = max_length
        self.cache_dir = cache_dir
        
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        logger.info(f"Using device: {self.device}")
        
        self._model = None
        self._tokenizer = None
        self._loaded = False
        
    def load_model(self):
        """Load the pre-trained model and tokenizer."""
        if self._loaded:
            return
        
        try:
            from transformers import AutoModel, AutoTokenizer
            
            logger.info(f"Loading model: {self.model_name}")
            
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir
            )
            
            self._model = AutoModel.from_pretrained(
                self.model_name,
                cache_dir=self.cache_dir
            )
            
            self._model.to(self.device)
            self._model.eval()
            
            self._loaded = True
            logger.info("Model loaded successfully")
            
        except ImportError:
            raise ImportError(
                "transformers library required. Install with: pip install transformers"
            )
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
    
    def embed_code(
        self,
        code_snippets: Union[str, List[str]],
        pooling: str = 'cls',
        batch_size: int = 8,
        show_progress: bool = True
    ) -> np.ndarray:
        """
        Generate embeddings for code snippets.
        
        Args:
            code_snippets: Single code string or list of code strings
            pooling: Pooling strategy ('cls', 'mean', 'max')
            batch_size: Batch size for processing
            show_progress: Whether to show progress bar
            
        Returns:
            Embedding matrix of shape (n_samples, embedding_dim)
        """
        self.load_model()
        
        if isinstance(code_snippets, str):
            code_snippets = [code_snippets]
        
        embeddings = []
        
        iterator = range(0, len(code_snippets), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Generating embeddings")
        
        with torch.no_grad():
            for i in iterator:
                batch = code_snippets[i:i + batch_size]
                batch_embeddings = self._embed_batch(batch, pooling)
                embeddings.append(batch_embeddings)
        
        return np.vstack(embeddings)
    
    def _embed_batch(self, batch: List[str], pooling: str) -> np.ndarray:
        """
        Embed a batch of code snippets.
        
        Args:
            batch: List of code strings
            pooling: Pooling strategy
            
        Returns:
            Batch embeddings
        """
        # Tokenize
        inputs = self._tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Forward pass
        outputs = self._model(**inputs)
        
        # Get hidden states
        hidden_states = outputs.last_hidden_state
        
        # Apply pooling
        if pooling == 'cls':
            # Use [CLS] token embedding
            embeddings = hidden_states[:, 0, :]
        elif pooling == 'mean':
            # Mean pooling over all tokens (excluding padding)
            attention_mask = inputs['attention_mask'].unsqueeze(-1)
            masked_hidden = hidden_states * attention_mask
            sum_hidden = masked_hidden.sum(dim=1)
            count = attention_mask.sum(dim=1)
            embeddings = sum_hidden / count
        elif pooling == 'max':
            # Max pooling over all tokens
            embeddings = hidden_states.max(dim=1)[0]
        else:
            raise ValueError(f"Unknown pooling strategy: {pooling}")
        
        return embeddings.cpu().numpy()
    
    def get_embedding_dim(self) -> int:
        """Get the dimension of the embeddings."""
        self.load_model()
        return self._model.config.hidden_size


class SimpleCodeEmbedder:
    """
    Simple code embedding using basic NLP techniques.
    
    Provides embeddings without requiring large pre-trained models.
    Useful for quick experiments or when GPU is not available.
    """
    
    def __init__(
        self,
        embedding_dim: int = 128,
        vocab_size: int = 10000,
        method: str = 'tfidf'
    ):
        """
        Initialize simple embedder.
        
        Args:
            embedding_dim: Output embedding dimension
            vocab_size: Maximum vocabulary size
            method: Embedding method ('tfidf', 'bow', 'hash')
        """
        self.embedding_dim = embedding_dim
        self.vocab_size = vocab_size
        self.method = method
        
        self._vectorizer = None
        self._svd = None
        self._fitted = False
        
    def fit(self, code_snippets: List[str]):
        """
        Fit the embedder on code snippets.
        
        Args:
            code_snippets: List of code strings for fitting
        """
        from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer, HashingVectorizer
        from sklearn.decomposition import TruncatedSVD
        
        # Create vectorizer
        if self.method == 'tfidf':
            self._vectorizer = TfidfVectorizer(
                max_features=self.vocab_size,
                token_pattern=r'[a-zA-Z_][a-zA-Z0-9_]*|[0-9]+|[^\s\w]'
            )
        elif self.method == 'bow':
            self._vectorizer = CountVectorizer(
                max_features=self.vocab_size,
                token_pattern=r'[a-zA-Z_][a-zA-Z0-9_]*|[0-9]+|[^\s\w]'
            )
        elif self.method == 'hash':
            self._vectorizer = HashingVectorizer(
                n_features=self.vocab_size,
                token_pattern=r'[a-zA-Z_][a-zA-Z0-9_]*|[0-9]+|[^\s\w]'
            )
        
        # Fit vectorizer
        X = self._vectorizer.fit_transform(code_snippets)
        
        # Reduce dimensionality
        if self.embedding_dim < X.shape[1]:
            self._svd = TruncatedSVD(n_components=self.embedding_dim, random_state=42)
            self._svd.fit(X)
        
        self._fitted = True
        logger.info(f"Fitted {self.method} embedder with vocab size {self.vocab_size}")
        
        return self
    
    def transform(self, code_snippets: List[str]) -> np.ndarray:
        """
        Transform code snippets to embeddings.
        
        Args:
            code_snippets: List of code strings
            
        Returns:
            Embedding matrix
        """
        if not self._fitted:
            raise RuntimeError("Embedder must be fitted first")
        
        X = self._vectorizer.transform(code_snippets)
        
        if self._svd is not None:
            X = self._svd.transform(X)
        else:
            X = X.toarray()
        
        return X
    
    def fit_transform(self, code_snippets: List[str]) -> np.ndarray:
        """Fit and transform in one step."""
        return self.fit(code_snippets).transform(code_snippets)


class EmbeddingCache:
    """
    Cache for code embeddings to avoid recomputation.
    """
    
    def __init__(self, cache_dir: str = "data/embeddings_cache"):
        """
        Initialize embedding cache.
        
        Args:
            cache_dir: Directory for caching embeddings
        """
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
    def get_cache_key(self, code: str, model_name: str) -> str:
        """Generate cache key for a code snippet."""
        import hashlib
        content = f"{model_name}:{code}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(self, key: str) -> Optional[np.ndarray]:
        """Get cached embedding."""
        path = os.path.join(self.cache_dir, f"{key}.npy")
        if os.path.exists(path):
            return np.load(path)
        return None
    
    def set(self, key: str, embedding: np.ndarray):
        """Cache an embedding."""
        path = os.path.join(self.cache_dir, f"{key}.npy")
        np.save(path, embedding)
    
    def clear(self):
        """Clear all cached embeddings."""
        import shutil
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)
            os.makedirs(self.cache_dir)


def create_embedder(
    method: str = 'codebert',
    **kwargs
) -> Union[CodeBERTEmbedder, SimpleCodeEmbedder]:
    """
    Factory function to create an appropriate embedder.
    
    Args:
        method: Embedding method ('codebert', 'simple', 'tfidf')
        **kwargs: Additional arguments for the embedder
        
    Returns:
        Initialized embedder instance
    """
    if method == 'codebert':
        return CodeBERTEmbedder(**kwargs)
    elif method in ['simple', 'tfidf', 'bow', 'hash']:
        return SimpleCodeEmbedder(method=method if method != 'simple' else 'tfidf', **kwargs)
    else:
        raise ValueError(f"Unknown embedding method: {method}")
