"""
AI Bug Predictor - Main Entry Point

Research system for software defect prediction using ML and Deep Learning.

Author: AI Bug Predictor Research Team
"""

import argparse
import logging
import sys
from pathlib import Path

from preprocessing import DatasetLoader
from experiments import ExperimentConfig, ExperimentRunner, create_default_config

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def main():
    """Main entry point for the AI Bug Predictor."""
    parser = argparse.ArgumentParser(
        description="AI Bug Predictor - Software Defect Prediction Research System"
    )
    
    # Experiment mode
    parser.add_argument(
        '--mode',
        type=str,
        default='experiment',
        choices=['experiment', 'list-datasets', 'create-config'],
        help='Execution mode'
    )
    
    # Experiment configuration
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to experiment configuration file (YAML)'
    )
    
    # Quick experiment options
    parser.add_argument(
        '--dataset',
        type=str,
        default=None,
        help='Dataset filename (for quick experiments)'
    )
    
    parser.add_argument(
        '--models',
        type=str,
        nargs='+',
        default=None,
        help='Model types to train (lr, rf, svm, mlp)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='experiments/results',
        help='Output directory for results'
    )
    
    # Data directory
    parser.add_argument(
        '--data-dir',
        type=str,
        default='data/raw',
        help='Directory containing datasets'
    )
    
    args = parser.parse_args()
    
    # Execute based on mode
    if args.mode == 'list-datasets':
        list_datasets(args.data_dir)
    
    elif args.mode == 'create-config':
        create_config_file(args.output)
    
    elif args.mode == 'experiment':
        run_experiment_mode(args)
    
    else:
        parser.print_help()
        sys.exit(1)


def list_datasets(data_dir: str):
    """List available datasets."""
    logger.info(f"Scanning for datasets in: {data_dir}")
    
    loader = DatasetLoader(data_dir)
    datasets = loader.list_available_datasets()
    
    if datasets:
        print("\nAvailable datasets:")
        for i, dataset in enumerate(datasets, 1):
            print(f"  {i}. {dataset}")
    else:
        print(f"\nNo datasets found in {data_dir}")
        print("Please download PROMISE or NASA MDP datasets and place them in this directory.")


def create_config_file(output_path: str):
    """Create a default configuration file."""
    config = create_default_config()
    
    output_file = Path(output_path) / "default_config.yaml"
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    config.save(str(output_file))
    
    print(f"\nDefault configuration created: {output_file}")
    print("Edit this file and run with: python main.py --config <config_file>")


def run_experiment_mode(args):
    """Run an experiment."""
    # Load or create configuration
    if args.config:
        logger.info(f"Loading configuration from: {args.config}")
        config = ExperimentConfig.load(args.config)
    else:
        logger.info("Creating configuration from command-line arguments")
        
        # Use command-line arguments
        if args.dataset:
            datasets = [args.dataset]
        else:
            datasets = ["kc1.csv"]  # Default
        
        models = args.models if args.models else ["lr", "rf", "svm"]
        
        config = ExperimentConfig(
            name="cli_experiment",
            description="Experiment from command-line",
            datasets=datasets,
            models=models,
            data_dir=args.data_dir,
            output_dir=args.output
        )
    
    # Run experiment
    logger.info("="*80)
    logger.info(f"EXPERIMENT: {config.name}")
    logger.info("="*80)
    
    try:
        runner = ExperimentRunner(config)
        results = runner.run()
        
        logger.info("\nExperiment completed successfully!")
        logger.info(f"Results saved to: {runner.output_dir}")
        
        # Print summary
        print("\n" + "="*80)
        print("RESULTS SUMMARY")
        print("="*80)
        
        comparison_df = runner.comparison.get_summary_table()
        if not comparison_df.empty:
            print(comparison_df.to_string(index=False))
        
        print("\n" + runner.comparison.generate_report())
        
    except Exception as e:
        logger.error(f"Experiment failed: {e}")
        logger.exception(e)
        sys.exit(1)


if __name__ == "__main__":
    main()
