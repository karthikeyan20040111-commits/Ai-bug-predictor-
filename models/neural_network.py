"""
Neural Network Classifier for AI Bug Predictor.

Implements a configurable MLP classifier using PyTorch
for deep learning-based defect prediction.

Author: AI Bug Predictor Research Team
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, TensorDataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

from .base_model import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MLPNetwork(nn.Module):
    """
    Multi-Layer Perceptron network for binary classification.
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int] = [128, 64],
        dropout: float = 0.3,
        activation: str = 'relu'
    ):
        """
        Initialize MLP network.
        
        Args:
            input_dim: Number of input features
            hidden_dims: List of hidden layer dimensions
            dropout: Dropout probability
            activation: Activation function ('relu', 'tanh', 'leaky_relu')
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        
        # Build layers
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.BatchNorm1d(hidden_dim))
            
            if activation == 'relu':
                layers.append(nn.ReLU())
            elif activation == 'tanh':
                layers.append(nn.Tanh())
            elif activation == 'leaky_relu':
                layers.append(nn.LeakyReLU(0.1))
            
            layers.append(nn.Dropout(dropout))
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, 2))  # Binary classification
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass."""
        return self.network(x)


class MLPClassifier(BaseModel):
    """
    MLP Classifier for software defect prediction.
    
    A configurable neural network with:
    - Multiple hidden layers
    - Batch normalization
    - Dropout regularization
    - Early stopping
    """
    
    DEFAULT_PARAMS = {
        'hidden_dims': [128, 64],
        'dropout': 0.3,
        'activation': 'relu',
        'learning_rate': 0.001,
        'batch_size': 32,
        'epochs': 100,
        'patience': 10,  # Early stopping patience
    }
    
    def __init__(self, random_state: int = 42, **kwargs):
        """
        Initialize MLP classifier.
        
        Args:
            random_state: Random seed
            **kwargs: Override default parameters
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for MLPClassifier")
        
        super().__init__(name="MLPClassifier", random_state=random_state)
        
        self._hyperparameters = {**self.DEFAULT_PARAMS, **kwargs}
        
        # Set seeds for reproducibility
        torch.manual_seed(random_state)
        np.random.seed(random_state)
        
        # Device selection
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        self._network: Optional[MLPNetwork] = None
        self._training_history: Dict[str, List[float]] = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
    
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> 'MLPClassifier':
        """
        Train the MLP classifier.
        
        Args:
            X: Training features
            y: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
            **kwargs: Additional training arguments
            
        Returns:
            self for method chaining
        """
        # Create network
        input_dim = X.shape[1]
        self._network = MLPNetwork(
            input_dim=input_dim,
            hidden_dims=self._hyperparameters['hidden_dims'],
            dropout=self._hyperparameters['dropout'],
            activation=self._hyperparameters['activation']
        )
        self._network.to(self.device)
        
        # Compute class weights for imbalanced data
        class_counts = np.bincount(y.astype(int))
        class_weights = torch.FloatTensor([1.0 / c for c in class_counts])
        class_weights = class_weights / class_weights.sum()
        class_weights = class_weights.to(self.device)
        
        # Loss and optimizer
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = optim.Adam(
            self._network.parameters(),
            lr=self._hyperparameters['learning_rate']
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode='min', patience=5, factor=0.5
        )
        
        # Create data loaders
        train_loader = self._create_dataloader(X, y, shuffle=True)
        
        val_loader = None
        if X_val is not None and y_val is not None:
            val_loader = self._create_dataloader(X_val, y_val, shuffle=False)
        
        # Training loop
        best_val_loss = float('inf')
        patience_counter = 0
        best_state = None
        
        epochs = self._hyperparameters['epochs']
        patience = self._hyperparameters['patience']
        
        logger.info(f"Training {self.name} for up to {epochs} epochs")
        
        for epoch in range(epochs):
            # Training phase
            train_loss, train_acc = self._train_epoch(
                train_loader, criterion, optimizer
            )
            self._training_history['train_loss'].append(train_loss)
            self._training_history['train_acc'].append(train_acc)
            
            # Validation phase
            if val_loader:
                val_loss, val_acc = self._evaluate(val_loader, criterion)
                self._training_history['val_loss'].append(val_loss)
                self._training_history['val_acc'].append(val_acc)
                
                scheduler.step(val_loss)
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self._network.state_dict().items()}
                else:
                    patience_counter += 1
                
                if patience_counter >= patience:
                    logger.info(f"Early stopping at epoch {epoch + 1}")
                    break
                
                if (epoch + 1) % 10 == 0:
                    logger.info(
                        f"Epoch {epoch + 1}: "
                        f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
                        f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
                    )
            else:
                if (epoch + 1) % 10 == 0:
                    logger.info(
                        f"Epoch {epoch + 1}: "
                        f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}"
                    )
        
        # Restore best model
        if best_state:
            self._network.load_state_dict(best_state)
        
        self._fitted = True
        logger.info("Training complete")
        
        return self
    
    def _create_dataloader(
        self,
        X: np.ndarray,
        y: np.ndarray,
        shuffle: bool = True
    ) -> DataLoader:
        """Create a PyTorch DataLoader."""
        X_tensor = torch.FloatTensor(X)
        y_tensor = torch.LongTensor(y.astype(int))
        
        dataset = TensorDataset(X_tensor, y_tensor)
        
        return DataLoader(
            dataset,
            batch_size=self._hyperparameters['batch_size'],
            shuffle=shuffle
        )
    
    def _train_epoch(
        self,
        dataloader: DataLoader,
        criterion: nn.Module,
        optimizer: optim.Optimizer
    ) -> Tuple[float, float]:
        """Train for one epoch."""
        self._network.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            
            optimizer.zero_grad()
            outputs = self._network(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += y_batch.size(0)
            correct += predicted.eq(y_batch).sum().item()
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def _evaluate(
        self,
        dataloader: DataLoader,
        criterion: nn.Module
    ) -> Tuple[float, float]:
        """Evaluate on validation/test data."""
        self._network.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for X_batch, y_batch in dataloader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                
                outputs = self._network(X_batch)
                loss = criterion(outputs, y_batch)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += y_batch.size(0)
                correct += predicted.eq(y_batch).sum().item()
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct / total
        
        return avg_loss, accuracy
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict class labels."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        
        self._network.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            outputs = self._network(X_tensor)
            _, predicted = outputs.max(1)
        
        return predicted.cpu().numpy()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        
        self._network.eval()
        X_tensor = torch.FloatTensor(X).to(self.device)
        
        with torch.no_grad():
            outputs = self._network(X_tensor)
            probabilities = torch.softmax(outputs, dim=1)
        
        return probabilities.cpu().numpy()
    
    def get_training_history(self) -> Dict[str, List[float]]:
        """Get training history."""
        return self._training_history.copy()
