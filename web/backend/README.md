# AI Bug Predictor - Web Backend

FastAPI backend for experiment execution and results visualization.

## Quick Start

```bash
# Install dependencies
pip install -r ../../requirements.txt

# Start server
python server.py
```

## API Documentation

Once running, visit:
- API Docs: http://localhost:8000/docs
- Alternative Docs: http://localhost:8000/redoc

## Endpoints

### GET /api/datasets
List available datasets from `data/raw/`

### POST /api/run-experiment
Run a new experiment

**Request Body**:
```json
{
  "dataset": "sample_dataset.csv",
  "models": ["lr", "rf", "svm"],
  "random_seed": 42
}
```

**Response**:
```json
{
  "experiment_id": "exp_20260203_110645",
  "status": "running",
  "message": "Experiment started successfully"
}
```

### GET /api/status/{experiment_id}
Get experiment status

### GET /api/results/{experiment_id}
Get experiment results with metrics

### GET /api/download/{experiment_id}/{file_type}
Download result files (summary, comparison, report, log)

### GET /api/experiments
List recent experiments

## Architecture

```
web/backend/
├── api.py                  # FastAPI application
├── server.py               # Uvicorn entry point
└── experiment_manager.py   # Experiment lifecycle management
```

## CORS Configuration

Allows requests from:
- http://localhost:5173 (Vite)
- http://localhost:3000 (Create React App)

## Background Tasks

Experiments run as background tasks to avoid blocking the API.
