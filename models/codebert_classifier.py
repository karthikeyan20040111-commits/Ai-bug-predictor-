"""
CodeBERT Classifier for AI Bug Predictor.

Fine-tuned CodeBERT model for software defect prediction.

Author: AI Bug Predictor Research Team
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from transformers import AutoModel, AutoTokenizer, AdamW, get_linear_schedule_with_warmup
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False

from .base_model import BaseModel

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CodeDataset(Dataset):
    """Dataset for code classification."""
    
    def __init__(self, codes: List[str], labels: np.ndarray, tokenizer, max_length: int = 512):
        self.codes = codes
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.codes)
    
    def __getitem__(self, idx):
        code = self.codes[idx]
        label = self.labels[idx]
        
        encoding = self.tokenizer(
            code,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'label': torch.tensor(label, dtype=torch.long)
        }


class CodeBERTClassifierNetwork(nn.Module):
    """CodeBERT with classification head."""
    
    def __init__(self, model_name: str = 'microsoft/codebert-base', num_classes: int = 2, dropout: float = 0.3):
        super().__init__()
        
        self.bert = AutoModel.from_pretrained(model_name)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_classes)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        pooled_output = outputs.last_hidden_state[:, 0, :]  # [CLS] token
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)
        return logits


class CodeBERTClassifier(BaseModel):
    """
    CodeBERT-based classifier for software defect prediction.
    
    Fine-tunes the pre-trained CodeBERT model for binary classification
    of buggy vs. non-buggy code.
    """
    
    DEFAULT_PARAMS = {
        'model_name': 'microsoft/codebert-base',
        'max_length': 512,
        'dropout': 0.3,
        'learning_rate': 2e-5,
        'batch_size': 8,
        'epochs': 5,
        'warmup_ratio': 0.1,
    }
    
    def __init__(self, random_state: int = 42, **kwargs):
        """
        Initialize CodeBERT classifier.
        
        Args:
            random_state: Random seed
            **kwargs: Override default parameters
        """
        if not TORCH_AVAILABLE:
            raise ImportError("PyTorch is required for CodeBERTClassifier")
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers library is required for CodeBERTClassifier")
        
        super().__init__(name="CodeBERTClassifier", random_state=random_state)
        
        self._hyperparameters = {**self.DEFAULT_PARAMS, **kwargs}
        
        # Set seeds
        torch.manual_seed(random_state)
        np.random.seed(random_state)
        
        # Device selection
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        self._tokenizer = None
        self._network: Optional[CodeBERTClassifierNetwork] = None
        self._training_history: Dict[str, List[float]] = {
            'train_loss': [],
            'val_loss': [],
            'train_acc': [],
            'val_acc': []
        }
    
    def _load_tokenizer(self):
        """Load the tokenizer."""
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self._hyperparameters['model_name']
            )
    
    def fit(
        self,
        X: List[str],  # List of code snippets
        y: np.ndarray,
        X_val: Optional[List[str]] = None,
        y_val: Optional[np.ndarray] = None,
        **kwargs
    ) -> 'CodeBERTClassifier':
        """
        Fine-tune CodeBERT on labeled code.
        
        Args:
            X: List of code snippets
            y: Labels (0 = clean, 1 = defective)
            X_val: Validation code snippets
            y_val: Validation labels
            
        Returns:
            self for method chaining
        """
        logger.info(f"Fine-tuning {self.name}")
        
        # Load tokenizer and model
        self._load_tokenizer()
        self._network = CodeBERTClassifierNetwork(
            model_name=self._hyperparameters['model_name'],
            dropout=self._hyperparameters['dropout']
        )
        self._network.to(self.device)
        
        # Create datasets
        train_dataset = CodeDataset(
            X, y, self._tokenizer, self._hyperparameters['max_length']
        )
        train_loader = DataLoader(
            train_dataset,
            batch_size=self._hyperparameters['batch_size'],
            shuffle=True
        )
        
        val_loader = None
        if X_val is not None and y_val is not None:
            val_dataset = CodeDataset(
                X_val, y_val, self._tokenizer, self._hyperparameters['max_length']
            )
            val_loader = DataLoader(
                val_dataset,
                batch_size=self._hyperparameters['batch_size'],
                shuffle=False
            )
        
        # Optimizer and scheduler
        optimizer = AdamW(
            self._network.parameters(),
            lr=self._hyperparameters['learning_rate']
        )
        
        total_steps = len(train_loader) * self._hyperparameters['epochs']
        warmup_steps = int(total_steps * self._hyperparameters['warmup_ratio'])
        
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_steps
        )
        
        # Loss function with class weights
        class_counts = np.bincount(y.astype(int))
        class_weights = torch.FloatTensor([1.0 / c for c in class_counts])
        class_weights = class_weights / class_weights.sum()
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(self.device))
        
        # Training loop
        best_val_loss = float('inf')
        best_state = None
        
        for epoch in range(self._hyperparameters['epochs']):
            # Training
            train_loss, train_acc = self._train_epoch(
                train_loader, criterion, optimizer, scheduler
            )
            self._training_history['train_loss'].append(train_loss)
            self._training_history['train_acc'].append(train_acc)
            
            # Validation
            if val_loader:
                val_loss, val_acc = self._evaluate(val_loader, criterion)
                self._training_history['val_loss'].append(val_loss)
                self._training_history['val_acc'].append(val_acc)
                
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.cpu().clone() for k, v in self._network.state_dict().items()}
                
                logger.info(
                    f"Epoch {epoch + 1}: "
                    f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}, "
                    f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}"
                )
            else:
                logger.info(
                    f"Epoch {epoch + 1}: "
                    f"train_loss={train_loss:.4f}, train_acc={train_acc:.4f}"
                )
        
        # Restore best model
        if best_state:
            self._network.load_state_dict(best_state)
        
        self._fitted = True
        logger.info("Fine-tuning complete")
        
        return self
    
    def _train_epoch(self, dataloader, criterion, optimizer, scheduler):
        """Train for one epoch."""
        self._network.train()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        for batch in dataloader:
            input_ids = batch['input_ids'].to(self.device)
            attention_mask = batch['attention_mask'].to(self.device)
            labels = batch['label'].to(self.device)
            
            optimizer.zero_grad()
            outputs = self._network(input_ids, attention_mask)
            loss = criterion(outputs, labels)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(self._network.parameters(), 1.0)
            
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
        
        return total_loss / len(dataloader), correct / total
    
    def _evaluate(self, dataloader, criterion):
        """Evaluate on validation data."""
        self._network.eval()
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels = batch['label'].to(self.device)
                
                outputs = self._network(input_ids, attention_mask)
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        return total_loss / len(dataloader), correct / total
    
    def predict(self, X: List[str]) -> np.ndarray:
        """Predict class labels for code snippets."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        
        self._network.eval()
        predictions = []
        
        dataset = CodeDataset(
            X, np.zeros(len(X)), self._tokenizer, self._hyperparameters['max_length']
        )
        dataloader = DataLoader(dataset, batch_size=self._hyperparameters['batch_size'])
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self._network(input_ids, attention_mask)
                _, predicted = outputs.max(1)
                predictions.extend(predicted.cpu().numpy())
        
        return np.array(predictions)
    
    def predict_proba(self, X: List[str]) -> np.ndarray:
        """Predict class probabilities for code snippets."""
        if not self._fitted:
            raise RuntimeError("Model must be fitted before prediction")
        
        self._network.eval()
        probabilities = []
        
        dataset = CodeDataset(
            X, np.zeros(len(X)), self._tokenizer, self._hyperparameters['max_length']
        )
        dataloader = DataLoader(dataset, batch_size=self._hyperparameters['batch_size'])
        
        with torch.no_grad():
            for batch in dataloader:
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                
                outputs = self._network(input_ids, attention_mask)
                probs = torch.softmax(outputs, dim=1)
                probabilities.extend(probs.cpu().numpy())
        
        return np.array(probabilities)
