# Quick Start Guide

This guide will help you get started with the AI Bug Predictor in minutes.

## Prerequisites

Before you begin, ensure you have Python 3.8+ installed.

## Step-by-Step Setup

### 1. Install Dependencies

```bash
cd d:\Karthi\ai-bug-predictor
pip install -r requirements.txt
```

**Expected time**: 2-3 minutes

### 2. Generate Sample Data

We've included a script to generate a sample dataset for testing:

```bash
python generate_sample_data.py
```

This creates `data/raw/sample_dataset.csv` with 500 synthetic code modules.

### 3. Verify Installation

```bash
python test_installation.py
```

You should see:
```
✓ Preprocessing module
✓ Feature engineering module
✓ Models module
✓ Evaluation module
✓ Experiments module

ALL TESTS PASSED!
```

### 4. Run Your First Experiment

**Option A: Quick Test (Fastest)**
```bash
python main.py --dataset sample_dataset.csv --models lr rf
```

**Option B: Full Baseline Experiment**
```bash
python main.py --dataset sample_dataset.csv --models lr rf svm
```

### 5. View Results

Results are saved to `experiments/results/cli_experiment/`:

- `summary.csv` - Performance metrics table
- `report.txt` - Detailed comparison report
- `experiment.log` - Execution log

**View summary**:
```bash
type experiments\results\cli_experiment\summary.csv
```

## Using Real Datasets

### Download PROMISE Datasets

1. Visit [PROMISE Repository on GitHub](https://github.com/ApoorvaKrisna/NASA-promise-dataset-repository)
2. Download CSV files (KC1, JM1, CM1, etc.)
3. Place them in `data/raw/`
4. Run: `python main.py --dataset kc1.csv --models lr rf svm`

### Kaggle Datasets

Download from [Kaggle Software Defect Prediction](https://www.kaggle.com/datasets/software-defect-prediction) and place in `data/raw/`.

## Common Commands

### List Available Datasets
```bash
python main.py --mode list-datasets
```

### Create Custom Configuration
```bash
python main.py --mode create-config
```

Then edit `experiments/results/default_config.yaml` and run:
```bash
python main.py --config experiments/results/default_config.yaml
```

### Train Specific Models
```bash
# Logistic Regression only
python main.py --dataset sample_dataset.csv --models lr

# Random Forest and SVM
python main.py --dataset sample_dataset.csv --models rf svm

# Include Neural Network (requires PyTorch)
python main.py --dataset sample_dataset.csv --models lr rf svm mlp
```

## Understanding Results

### Metrics Explained

- **Accuracy**: Overall correctness (0-1, higher is better)
- **Precision**: Of predicted defects, how many were correct
- **Recall**: Of actual defects, how many were found
- **F1-Score**: Balance between precision and recall
- **ROC-AUC**: Ability to distinguish classes (0.5-1.0)

### Example Output

```
Model         | Accuracy | Precision | Recall | F1    | ROC-AUC
--------------|----------|-----------|--------|-------|--------
RandomForest  | 0.8200   | 0.7500    | 0.6800 | 0.7100| 0.8500
LogisticReg   | 0.7800   | 0.7100    | 0.6500 | 0.6800| 0.8100
SVM           | 0.7900   | 0.7200    | 0.6600 | 0.6900| 0.8200
```

## Troubleshooting

### "No module named sklearn"
```bash
pip install scikit-learn
```

### "No module named torch" (for Neural Networks)
```bash
# For CPU only:
pip install torch --index-url https://download.pytorch.org/whl/cpu

# For GPU (if CUDA available):
pip install torch
```

### "No datasets found"
Make sure you've either:
- Run `python generate_sample_data.py`, OR
- Downloaded real datasets to `data/raw/`

## Next Steps

1. **Try Multiple Datasets**: Compare model performance across KC1, JM1, CM1
2. **Enable Cross-Validation**: Edit config to set `cross_validation: true`
3. **Experiment with Features**: Try different normalization methods
4. **Hyperparameter Tuning**: Enable in config for better performance

## Getting Help

For issues, check:
- README.md - Full documentation
- implementation_plan.md - Technical details
- experiment.log - Detailed execution logs
