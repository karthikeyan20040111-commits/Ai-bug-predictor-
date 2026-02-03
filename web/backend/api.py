"""
FastAPI Backend for AI Bug Predictor Web Interface.

Provides REST API for experiment execution and results visualization.

Author: AI Bug Predictor Research Team
"""

import sys
import os
from pathlib import Path

# Add parent directory to path to import ML modules
sys.path.append(str(Path(__file__).parent.parent.parent))

from fastapi import FastAPI, BackgroundTasks, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional
import logging

from preprocessing import DatasetLoader
from experiments import ExperimentConfig, ExperimentRunner
from web.backend.experiment_manager import ExperimentManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="AI Bug Predictor API",
    description="REST API for software defect prediction experiments",
    version="1.0.0"
)

# Configure CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000"],  # React dev servers
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize managers
# Use absolute path to data directory (project root / data / raw)
PROJECT_ROOT = Path(__file__).parent.parent.parent
data_loader = DatasetLoader(str(PROJECT_ROOT / "data" / "raw"))
exp_manager = ExperimentManager(str(PROJECT_ROOT / "experiments" / "web_results"))

# Request/Response models
class RunExperimentRequest(BaseModel):
    dataset: str
    models: List[str]
    random_seed: Optional[int] = 42


class RunExperimentResponse(BaseModel):
    experiment_id: str
    status: str
    message: str


class ExperimentStatus(BaseModel):
    experiment_id: str
    status: str
    dataset: str
    models: List[str]
    created_at: str
    started_at: Optional[str]
    completed_at: Optional[str]
    error: Optional[str]


# Background task to run experiment
def run_experiment_task(exp_id: str, dataset: str, models: List[str], random_seed: int):
    """
    Background task to execute ML experiment.
    
    Args:
        exp_id: Experiment ID
        dataset: Dataset filename
        models: List of model types
        random_seed: Random seed for reproducibility
    """
    try:
        logger.info(f"Starting experiment {exp_id}")
        exp_manager.update_status(exp_id, "running")
        
        # Create experiment configuration
        # Use absolute path to ensure files are saved to the correct location
        config = ExperimentConfig(
            name=exp_id,
            datasets=[dataset],
            models=models,
            random_seed=random_seed,
            data_dir=str(PROJECT_ROOT / "data" / "raw"),
            output_dir=str(PROJECT_ROOT / "experiments" / "web_results"),
            training={
                "cross_validation": False,  # Disable CV for faster results
                "n_cv_folds": 5
            }
        )
        
        # Run experiment
        runner = ExperimentRunner(config)
        results = runner.run()
        
        logger.info(f"Experiment {exp_id} completed successfully")
        exp_manager.update_status(exp_id, "completed")
        
    except Exception as e:
        logger.error(f"Experiment {exp_id} failed: {e}")
        exp_manager.update_status(exp_id, "failed", error=str(e))


# API Endpoints

@app.get("/")
def root():
    """Root endpoint."""
    return {
        "message": "AI Bug Predictor API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/api/datasets")
def list_datasets():
    """
    List available datasets.
    
    Returns:
        List of dataset filenames in data/raw/
    """
    try:
        datasets = data_loader.list_available_datasets()
        return {
            "datasets": datasets,
            "count": len(datasets)
        }
    except Exception as e:
        logger.error(f"Error listing datasets: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/run-experiment", response_model=RunExperimentResponse)
def run_experiment(
    request: RunExperimentRequest,
    background_tasks: BackgroundTasks
):
    """
    Run a new experiment.
    
    Args:
        request: Experiment configuration
        background_tasks: FastAPI background tasks
        
    Returns:
        Experiment ID and status
    """
    # Validate dataset exists
    available_datasets = data_loader.list_available_datasets()
    if request.dataset not in available_datasets:
        raise HTTPException(
            status_code=404,
            detail=f"Dataset '{request.dataset}' not found. Available: {available_datasets}"
        )
    
    # Validate models
    valid_models = ["lr", "rf", "svm", "mlp"]
    invalid_models = [m for m in request.models if m not in valid_models]
    if invalid_models:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid models: {invalid_models}. Valid: {valid_models}"
        )
    
    if not request.models:
        raise HTTPException(status_code=400, detail="At least one model must be selected")
    
    # Create experiment
    try:
        exp_id = exp_manager.create_experiment(request.dataset, request.models)
        
        # Schedule background task
        background_tasks.add_task(
            run_experiment_task,
            exp_id,
            request.dataset,
            request.models,
            request.random_seed
        )
        
        logger.info(f"Created experiment {exp_id} for dataset {request.dataset}")
        
        return RunExperimentResponse(
            experiment_id=exp_id,
            status="running",
            message=f"Experiment {exp_id} started successfully"
        )
        
    except Exception as e:
        logger.error(f"Error creating experiment: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/experiments")
def list_experiments(limit: int = 10):
    """
    List recent experiments.
    
    Args:
        limit: Maximum number of experiments to return
        
    Returns:
        List of experiments with metadata
    """
    try:
        experiments = exp_manager.list_experiments(limit)
        return {
            "experiments": experiments,
            "count": len(experiments)
        }
    except Exception as e:
        logger.error(f"Error listing experiments: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/status/{experiment_id}", response_model=ExperimentStatus)
def get_experiment_status(experiment_id: str):
    """
    Get experiment status.
    
    Args:
        experiment_id: Experiment ID
        
    Returns:
        Experiment status and metadata
    """
    try:
        status = exp_manager.get_status(experiment_id)
        
        if status.get("status") == "not_found":
            raise HTTPException(status_code=404, detail=f"Experiment {experiment_id} not found")
        
        # Map 'id' field to 'experiment_id' for the response model
        # Handle both cases: some experiments have 'id', some have 'experiment_id'
        if 'id' in status:
            status['experiment_id'] = status.pop('id')
        elif 'experiment_id' not in status:
            status['experiment_id'] = experiment_id
        
        return ExperimentStatus(**status)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching status for {experiment_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/results/{experiment_id}")
def get_experiment_results(experiment_id: str):
    """
    Get experiment results.
    
    Args:
        experiment_id: Experiment ID
        
    Returns:
        Results with metrics, best model, and file paths
    """
    try:
        results = exp_manager.get_results(experiment_id)
        return results
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        logger.error(f"Error fetching results for {experiment_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/download/{experiment_id}/{file_type}")
def download_file(experiment_id: str, file_type: str):
    """
    Download result files.
    
    Args:
        experiment_id: Experiment ID
        file_type: File type (summary, comparison, report, log)
        
    Returns:
        File download
    """
    try:
        results = exp_manager.get_results(experiment_id)
        
        if results["status"] != "completed":
            raise HTTPException(status_code=400, detail="Experiment not completed")
        
        file_path = results["files"].get(file_type)
        
        if not file_path or not Path(file_path).exists():
            raise HTTPException(status_code=404, detail=f"File type '{file_type}' not found")
        
        return FileResponse(
            path=file_path,
            filename=f"{experiment_id}_{file_type}.{Path(file_path).suffix[1:]}",
            media_type='application/octet-stream'
        )
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error downloading file: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/health")
def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "service": "AI Bug Predictor API",
        "version": "1.0.0"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, reload=True)
