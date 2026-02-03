# AI Bug Predictor

A research-oriented AI system for predicting bug-prone source code modules using machine learning and deep learning.

## Overview

This system analyzes software metrics and learns patterns from real-world defective code to classify modules as **buggy** or **bug-free** with probability scores. It is designed for **pure research** with no GUI or IDE integration.

## Features

- ✅ Multiple ML models: Logistic Regression, Random Forest, SVM, Neural Networks
- ✅ Deep learning with CodeBERT for semantic code analysis
- ✅ Comprehensive evaluation metrics (Accuracy, Precision, Recall, F1, ROC-AUC)
- ✅ Class imbalance handling (SMOTE, class weights)
- ✅ Cross-validation and hyperparameter tuning
- ✅ Modular feature engineering pipeline
- ✅ Reproducible experiments with configurable settings

## Installation

### Prerequisites

- Python 3.8+
- pip

### Setup

```bash
# Clone or navigate to the project
cd ai-bug-predictor

# Install dependencies
pip install -r requirements.txt
```

## Datasets

Download PROMISE or NASA MDP datasets:

- **PROMISE**: [GitHub Repository](https://github.com/ApoorvaKrisna/NASA-promise-dataset-repository)
- **Kaggle**: [Software Defect Dataset](https://www.kaggle.com/datasets/uciml/software-defect-prediction)

Place downloaded CSV/ARFF files in `data/raw/`.

## Quick Start

### List Available Datasets

```bash
python main.py --mode list-datasets
```

### Run a Quick Experiment

```bash
python main.py --dataset kc1.csv --models lr rf svm
```

### Create Configuration File

```bash
python main.py --mode create-config
```

Edit `experiments/results/default_config.yaml` and run:

```bash
python main.py --config experiments/results/default_config.yaml
```

## Project Structure

```
ai-bug-predictor/
├── data/
│   ├── raw/                    # Place datasets here
│   └── processed/              # Processed datasets
├── preprocessing/
│   ├── data_loader.py          # Dataset loading
│   ├── normalizer.py           # Feature normalization
│   └── splitter.py             # Train/val/test splitting
├── feature_engineering/
│   ├── static_metrics.py       # Static code metrics
│   ├── semantic_embeddings.py  # CodeBERT embeddings
│   └── feature_pipeline.py     # Unified feature extraction
├── models/
│   ├── traditional_ml.py       # LR, RF, SVM
│   ├── neural_network.py       # MLP classifier
│   ├── codebert_classifier.py  # CodeBERT fine-tuning
│   └── trainer.py              # Training orchestration
├── evaluation/
│   ├── metrics.py              # Metrics calculation
│   └── comparison.py           # Model comparison
├── experiments/
│   ├── config.py               # Experiment configuration
│   └── run_experiment.py       # Experiment runner
├── main.py                     # Entry point
├── requirements.txt
└── README.md
```

## Usage Examples

### Example 1: Train on Single Dataset

```python
from preprocessing import DatasetLoader, DataSplitter, FeatureNormalizer
from models import create_model
from evaluation import evaluate_model

# Load data
loader = DatasetLoader("data/raw")
df, X, y = loader.load_dataset("kc1.csv")

# Split data
splitter = DataSplitter()
splits = splitter.split(X, y)
X_train, y_train = splits['train']
X_test, y_test = splits['test']

# Normalize
normalizer = FeatureNormalizer(method='standard')
X_train_norm = normalizer.fit_transform(X_train)
X_test_norm = normalizer.transform(X_test)

# Train model
model = create_model('rf', random_state=42)
model.fit(X_train_norm, y_train)

# Evaluate
metrics = evaluate_model(model, X_test_norm, y_test)
print(metrics)
```

### Example 2: Compare Multiple Models

```python
from models import ModelTrainer
from evaluation import ModelComparison

# Train multiple models
trainer = ModelTrainer(random_state=42, handle_imbalance='smote')
models = trainer.train_all_models(
    X_train_norm, y_train,
    X_val_norm, y_val,
    model_types=['lr', 'rf', 'svm']
)

# Compare
comparison = ModelComparison()
comparison.evaluate_models(models, X_test_norm, y_test)

# Get results
print(comparison.get_summary_table())
print(comparison.generate_report())
```

### Example 3: Run Full Experiment

```python
from experiments import ExperimentConfig, run_experiment

config = ExperimentConfig(
    name="baseline_experiment",
    datasets=["kc1.csv", "jm1.csv"],
    models=["lr", "rf", "svm", "mlp"],
    preprocessing={"handle_imbalance": "smote"},
    training={"cross_validation": True, "n_cv_folds": 5}
)

results = run_experiment(config)
```

## Evaluation Metrics

The system computes:

- **Accuracy**: Overall correctness
- **Precision**: Fraction of predicted defects that are true defects
- **Recall**: Fraction of actual defects detected
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve
- **MCC**: Matthews Correlation Coefficient
- **Confusion Matrix**: TP, FP, TN, FN

## Class Imbalance Handling

Defect datasets are typically imbalanced (90% clean, 10% defective). The system supports:

- **SMOTE**: Synthetic Minority Over-sampling
- **Class Weights**: Automatic weight adjustment
- **Undersampling**: Random undersampling of majority class

## Models

### Traditional ML
- **Logistic Regression**: Fast baseline with L2 regularization
- **Random Forest**: Ensemble of decision trees
- **SVM**: Support Vector Machine with RBF/linear kernels

### Deep Learning
- **MLP**: Multi-layer Perceptron with batch normalization and dropout
- **CodeBERT**: Fine-tuned transformer for semantic code understanding

## Configuration

Example `config.yaml`:

```yaml
name: my_experiment
description: Custom defect prediction experiment
random_seed: 42

datasets:
  - kc1.csv
  - jm1.csv

models:
  - lr
  - rf
  - svm

preprocessing:
  normalization: standard
  handle_imbalance: smote

training:
  cross_validation: true
  n_cv_folds: 5

output_dir: experiments/results
```

## Results

After running an experiment, results are saved to `experiments/results/<experiment_name>/`:

- `config.yaml`: Experiment configuration
- `comparison.csv`: Full results table
- `summary.csv`: Summary metrics table
- `report.txt`: Text report with rankings
- `experiment.log`: Execution log

## Citation

If you use this system in your research, please cite:

```bibtex
@misc{ai-bug-predictor-2026,
  title={AI Bug Predictor: A Research System for Software Defect Prediction},
  author={AI Bug Predictor Research Team},
  year={2026}
}
```

## License

This is a research system. Please check with your institution for licensing requirements.

## References

1. **PROMISE Repository**: [http://promise.site.uottawa.ca/SERepository/](http://promise.site.uottawa.ca/SERepository/)
2. **NASA MDP**: Metrics Data Program datasets
3. **CodeBERT**: [microsoft/codebert-base](https://huggingface.co/microsoft/codebert-base)

## Troubleshooting

### "No datasets found"
- Ensure datasets are in `data/raw/`
- Supported formats: CSV, JSON, ARFF

### "PyTorch not available"
- Install PyTorch: `pip install torch`
- For CPU-only: `pip install torch --index-url https://download.pytorch.org/whl/cpu`

### "Transformers library required"
- Install: `pip install transformers`

## Contact

For questions or issues, please create an issue in the repository.
