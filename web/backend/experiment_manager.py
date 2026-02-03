"""
Experiment Manager for Web Interface.

Handles experiment lifecycle: creation, tracking, status, and results retrieval.

Author: AI Bug Predictor Research Team
"""

import json
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd


class ExperimentManager:
    """Manage web-based experiments."""
    
    def __init__(self, base_dir: str = "experiments/web_results"):
        """
        Initialize experiment manager.
        
        Args:
            base_dir: Base directory for web experiment results
        """
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_file = self.base_dir / "experiments.json"
        
        # Load or create metadata
        self.experiments = self._load_metadata()
    
    def _load_metadata(self) -> Dict:
        """Load experiments metadata from JSON."""
        if self.metadata_file.exists():
            with open(self.metadata_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_metadata(self):
        """Save experiments metadata to JSON."""
        with open(self.metadata_file, 'w') as f:
            json.dump(self.experiments, f, indent=2)
    
    def create_experiment(
        self,
        dataset: str,
        models: List[str]
    ) -> str:
        """
        Create a new experiment.
        
        Args:
            dataset: Dataset filename
            models: List of model types
            
        Returns:
            Experiment ID
        """
        # Generate unique ID
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_id = f"exp_{timestamp}"
        
        # Create experiment directory
        exp_dir = self.base_dir / exp_id
        exp_dir.mkdir(parents=True, exist_ok=True)
        
        # Store metadata
        self.experiments[exp_id] = {
            "id": exp_id,
            "dataset": dataset,
            "models": models,
            "status": "pending",
            "created_at": datetime.now().isoformat(),
            "started_at": None,
            "completed_at": None,
            "error": None
        }
        self._save_metadata()
        
        return exp_id
    
    def update_status(
        self,
        exp_id: str,
        status: str,
        error: Optional[str] = None
    ):
        """
        Update experiment status.
        
        Args:
            exp_id: Experiment ID
            status: New status (pending, running, completed, failed)
            error: Error message if failed
        """
        if exp_id not in self.experiments:
            raise ValueError(f"Experiment {exp_id} not found")
        
        self.experiments[exp_id]["status"] = status
        
        if status == "running" and not self.experiments[exp_id]["started_at"]:
            self.experiments[exp_id]["started_at"] = datetime.now().isoformat()
        
        if status in ["completed", "failed"]:
            self.experiments[exp_id]["completed_at"] = datetime.now().isoformat()
        
        if error:
            self.experiments[exp_id]["error"] = error
        
        self._save_metadata()
    
    def get_status(self, exp_id: str) -> Dict:
        """
        Get experiment status.
        
        Args:
            exp_id: Experiment ID
            
        Returns:
            Status dictionary
        """
        # Reload metadata to get fresh data
        self.experiments = self._load_metadata()
        
        if exp_id not in self.experiments:
            return {"status": "not_found"}
        
        return self.experiments[exp_id]
    
    def get_results(self, exp_id: str) -> Dict:
        """
        Get experiment results.
        
        Args:
            exp_id: Experiment ID
            
        Returns:
            Results dictionary with metrics and file paths
        """
        # Reload metadata to get fresh data
        self.experiments = self._load_metadata()
        
        if exp_id not in self.experiments:
            raise ValueError(f"Experiment {exp_id} not found")
        
        exp_data = self.experiments[exp_id]
        
        if exp_data["status"] != "completed":
            return {
                "status": exp_data["status"],
                "error": exp_data.get("error"),
                "results": None
            }
        
        # Load results from CSV files
        exp_dir = self.base_dir / exp_id
        
        results = {
            "status": "completed",
            "metadata": exp_data,
            "metrics": None,
            "summary": None,
            "files": {}
        }
        
        # Load summary CSV
        summary_file = exp_dir / "summary.csv"
        if summary_file.exists():
            df = pd.read_csv(summary_file)
            results["summary"] = df.to_dict('records')
            
            # Calculate best model
            if 'f1' in df.columns:
                best_idx = df['f1'].idxmax()
                results["best_model"] = {
                    "name": df.loc[best_idx, 'model'],
                    "f1": float(df.loc[best_idx, 'f1']),
                    "accuracy": float(df.loc[best_idx, 'accuracy']) if 'accuracy' in df.columns else None
                }
        
        # Load comparison CSV
        comparison_file = exp_dir / "comparison.csv"
        if comparison_file.exists():
            df = pd.read_csv(comparison_file)
            results["metrics"] = df.to_dict('records')
        
        # File paths for download
        results["files"] = {
            "summary": str(summary_file) if summary_file.exists() else None,
            "comparison": str(comparison_file) if comparison_file.exists() else None,
            "report": str(exp_dir / "report.txt") if (exp_dir / "report.txt").exists() else None,
            "log": str(exp_dir / "experiment.log") if (exp_dir / "experiment.log").exists() else None
        }
        
        return results
    
    def list_experiments(self, limit: int = 10) -> List[Dict]:
        """
        List recent experiments.
        
        Args:
            limit: Maximum number of experiments to return
            
        Returns:
            List of experiment metadata
        """
        # Reload metadata to get fresh data
        self.experiments = self._load_metadata()
        
        # Sort by created_at descending
        sorted_exps = sorted(
            self.experiments.values(),
            key=lambda x: x['created_at'],
            reverse=True
        )
        
        return sorted_exps[:limit]
    
    def cleanup_old_experiments(self, days: int = 7):
        """
        Remove experiments older than specified days.
        
        Args:
            days: Age threshold in days
        """
        cutoff = time.time() - (days * 24 * 60 * 60)
        
        to_remove = []
        for exp_id, exp_data in self.experiments.items():
            created = datetime.fromisoformat(exp_data['created_at']).timestamp()
            if created < cutoff:
                to_remove.append(exp_id)
                # Remove directory
                exp_dir = self.base_dir / exp_id
                if exp_dir.exists():
                    import shutil
                    shutil.rmtree(exp_dir)
        
        for exp_id in to_remove:
            del self.experiments[exp_id]
        
        self._save_metadata()
        
        return len(to_remove)
