"""
Experiment tracker with W&B-compatible logging.
Tracks hyperparameters, metrics, and artifacts across runs.
Falls back to local JSON logging if W&B is unavailable.
"""
import os
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, Any, Optional, List
from backend.core.config import BASE_DIR


EXPERIMENTS_DIR = BASE_DIR / "experiments"
EXPERIMENTS_DIR.mkdir(exist_ok=True)


class ExperimentTracker:
    """
    Lightweight experiment tracking system.
    Logs to local JSON files and optionally to Weights & Biases.
    """

    def __init__(
        self,
        project: str = "nemotron-reasoning-challenge",
        experiment_name: str = None,
        use_wandb: bool = False,
        wandb_entity: Optional[str] = None,
    ):
        self.project = project
        self.experiment_name = experiment_name or f"exp_{int(time.time())}"
        self.use_wandb = use_wandb
        self._wandb_run = None
        self._metrics_log: List[Dict] = []
        self._config: Dict = {}
        self._start_time = datetime.utcnow()

        # Create experiment directory
        self.exp_dir = EXPERIMENTS_DIR / self.experiment_name
        self.exp_dir.mkdir(exist_ok=True)

        # Initialize W&B if requested
        if use_wandb:
            try:
                import wandb
                self._wandb_run = wandb.init(
                    project=project,
                    name=experiment_name,
                    entity=wandb_entity,
                )
            except ImportError:
                print("[Tracker] wandb not installed, using local logging only")
                self.use_wandb = False
            except Exception as e:
                print(f"[Tracker] wandb init failed: {e}, using local logging only")
                self.use_wandb = False

    def log_config(self, config: Dict[str, Any]):
        """Log experiment configuration / hyperparameters."""
        self._config.update(config)

        # Save locally
        config_path = self.exp_dir / "config.json"
        with open(config_path, "w") as f:
            json.dump(self._config, f, indent=2, default=str)

        # Log to W&B
        if self.use_wandb and self._wandb_run:
            import wandb
            wandb.config.update(config)

        print(f"[Tracker] Config logged: {list(config.keys())}")

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None):
        """Log metrics at a specific training step."""
        entry = {
            "timestamp": datetime.utcnow().isoformat(),
            "step": step,
            **metrics,
        }
        self._metrics_log.append(entry)

        # Log to W&B
        if self.use_wandb and self._wandb_run:
            import wandb
            wandb.log(metrics, step=step)

    def log_evaluation(self, eval_results: Dict[str, Any]):
        """Log evaluation results."""
        eval_path = self.exp_dir / "evaluation.json"
        with open(eval_path, "w") as f:
            json.dump(eval_results, f, indent=2, default=str)

        if self.use_wandb and self._wandb_run:
            import wandb
            wandb.log({"eval": eval_results})

    def log_artifact(self, name: str, path: str, artifact_type: str = "model"):
        """Log an artifact (model checkpoint, dataset, etc.)."""
        artifacts_meta = self.exp_dir / "artifacts.json"
        artifacts = []
        if artifacts_meta.exists():
            with open(artifacts_meta, "r") as f:
                artifacts = json.load(f)

        artifacts.append({
            "name": name,
            "path": path,
            "type": artifact_type,
            "logged_at": datetime.utcnow().isoformat(),
        })

        with open(artifacts_meta, "w") as f:
            json.dump(artifacts, f, indent=2)

        if self.use_wandb and self._wandb_run:
            import wandb
            artifact = wandb.Artifact(name, type=artifact_type)
            artifact.add_dir(path)
            self._wandb_run.log_artifact(artifact)

    def finish(self, summary: Optional[Dict] = None):
        """Finalize the experiment and save all data."""
        end_time = datetime.utcnow()
        duration = (end_time - self._start_time).total_seconds()

        final_report = {
            "experiment_name": self.experiment_name,
            "project": self.project,
            "started_at": self._start_time.isoformat(),
            "ended_at": end_time.isoformat(),
            "duration_seconds": duration,
            "config": self._config,
            "metrics_count": len(self._metrics_log),
            "summary": summary or {},
        }

        # Save final report
        with open(self.exp_dir / "report.json", "w") as f:
            json.dump(final_report, f, indent=2, default=str)

        # Save all metrics
        with open(self.exp_dir / "metrics.json", "w") as f:
            json.dump(self._metrics_log, f, indent=2)

        if self.use_wandb and self._wandb_run:
            import wandb
            if summary:
                wandb.summary.update(summary)
            wandb.finish()

        print(f"[Tracker] Experiment '{self.experiment_name}' finished ({duration:.0f}s)")
        return final_report


def list_experiments() -> List[Dict]:
    """List all tracked experiments with their summary metrics."""
    experiments = []
    for exp_dir in sorted(EXPERIMENTS_DIR.iterdir()):
        if exp_dir.is_dir():
            report_path = exp_dir / "report.json"
            if report_path.exists():
                with open(report_path, "r") as f:
                    report = json.load(f)
                experiments.append({
                    "name": report.get("experiment_name", exp_dir.name),
                    "started_at": report.get("started_at"),
                    "duration": report.get("duration_seconds"),
                    "summary": report.get("summary", {}),
                })
            else:
                experiments.append({"name": exp_dir.name, "status": "in_progress"})
    return experiments


def compare_experiments(experiment_names: List[str] = None) -> List[Dict]:
    """
    Compare metrics across multiple experiments.
    If no names given, compare all.
    """
    experiments = list_experiments()
    if experiment_names:
        experiments = [e for e in experiments if e["name"] in experiment_names]

    print("\n" + "=" * 80)
    print("EXPERIMENT COMPARISON")
    print("=" * 80)
    print(f"{'Name':30s} {'Duration':>10s} {'Accuracy':>10s}")
    print("-" * 80)
    for exp in experiments:
        duration = f"{exp.get('duration', 0):.0f}s" if exp.get('duration') else "N/A"
        accuracy = exp.get("summary", {}).get("accuracy", "N/A")
        if isinstance(accuracy, float):
            accuracy = f"{accuracy:.4f}"
        print(f"{exp['name']:30s} {duration:>10s} {str(accuracy):>10s}")

    return experiments
