"""
End-to-end orchestration pipeline.
Chains together: Data Prep → Training → Evaluation → Submission
in a single automated flow.
"""
import os
import json
from datetime import datetime
from typing import Optional
from backend.core.config import TRAIN_CSV, TEST_CSV, ADAPTERS_DIR, SUBMISSIONS_DIR
from backend.ml_pipeline.data_prep import prepare_training_data, analyze_dataset
from backend.ml_pipeline.unsloth_trainer import train_with_unsloth
from backend.ml_pipeline.evaluate import run_evaluation
from backend.ml_pipeline.submission import create_submission_zip, validate_adapter
from backend.ml_pipeline.metrics import generate_eval_report
import pandas as pd


def run_full_pipeline(
    run_name: str = "full_pipeline_001",
    lora_rank: int = 32,
    lora_alpha: int = 32,
    learning_rate: float = 2e-4,
    num_epochs: int = 3,
    batch_size: int = 2,
    max_seq_length: int = 8192,
    balance_data: bool = True,
    samples_per_task: int = 2000,
    prompt_template: str = "reasoning_v1",
    eval_on_train: bool = True,
    eval_max_samples: int = 200,
    create_submission: bool = True,
) -> dict:
    """
    Run the complete pipeline end-to-end:
    
    Step 1: Analyze & prepare training data
    Step 2: Train LoRA adapter via Unsloth
    Step 3: Evaluate on training/test split
    Step 4: Generate detailed evaluation report
    Step 5: Package submission.zip
    """
    results = {"run_name": run_name, "started_at": datetime.utcnow().isoformat()}

    # ── Step 1: Data Preparation ──
    print("\n" + "=" * 60)
    print("STEP 1: Data Preparation")
    print("=" * 60)

    stats = analyze_dataset()
    results["dataset_stats"] = stats

    curated_path = prepare_training_data(
        balance=balance_data,
        samples_per_task=samples_per_task,
        prompt_template=prompt_template,
    )
    results["curated_data_path"] = curated_path

    # ── Step 2: LoRA Training ──
    print("\n" + "=" * 60)
    print("STEP 2: LoRA Fine-Tuning (Unsloth)")
    print("=" * 60)

    adapter_dir = train_with_unsloth(
        run_name=run_name,
        lora_rank=lora_rank,
        lora_alpha=lora_alpha,
        learning_rate=learning_rate,
        num_epochs=num_epochs,
        batch_size=batch_size,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
        prompt_template=prompt_template,
    )
    results["adapter_dir"] = adapter_dir

    # ── Step 3: Evaluation ──
    print("\n" + "=" * 60)
    print("STEP 3: Evaluation")
    print("=" * 60)

    eval_csv = TRAIN_CSV if eval_on_train else TEST_CSV
    eval_df = pd.read_csv(str(eval_csv))
    if eval_max_samples:
        eval_df = eval_df.head(eval_max_samples)

    accuracy, correct, total = run_evaluation(
        adapter_path=adapter_dir,
        test_df=eval_df,
        prompt_template=prompt_template,
    )
    results["evaluation"] = {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
    }

    # ── Step 4: Validation & Submission ──
    if create_submission:
        print("\n" + "=" * 60)
        print("STEP 4: Submission Packaging")
        print("=" * 60)

        validation = validate_adapter(adapter_dir)
        results["validation"] = validation

        if validation["valid"]:
            zip_path = create_submission_zip(adapter_dir, run_name)
            results["submission_zip"] = zip_path
        else:
            results["submission_zip"] = None
            print("WARNING: Adapter validation failed. No submission created.")

    results["completed_at"] = datetime.utcnow().isoformat()

    # Save run metadata
    meta_path = os.path.join(adapter_dir, "run_metadata.json")
    with open(meta_path, "w") as f:
        json.dump(results, f, indent=2, default=str)

    print("\n" + "=" * 60)
    print(f"PIPELINE COMPLETE: {run_name}")
    print(f"  Accuracy: {accuracy:.4f} ({correct}/{total})")
    if results.get("submission_zip"):
        print(f"  Submission: {results['submission_zip']}")
    print("=" * 60)

    return results


def run_iterative_experiment(
    experiments: list,
) -> list:
    """
    Run multiple experiments with different hyperparameters
    and compare results.
    
    Example:
        experiments = [
            {"run_name": "exp_r16_lr1e4", "lora_rank": 16, "learning_rate": 1e-4},
            {"run_name": "exp_r32_lr2e4", "lora_rank": 32, "learning_rate": 2e-4},
            {"run_name": "exp_r32_lr1e4_ep5", "lora_rank": 32, "learning_rate": 1e-4, "num_epochs": 5},
        ]
    """
    all_results = []
    for exp_config in experiments:
        defaults = {
            "lora_rank": 32, "lora_alpha": 32,
            "learning_rate": 2e-4, "num_epochs": 3,
            "batch_size": 2, "max_seq_length": 8192,
        }
        defaults.update(exp_config)

        print(f"\n{'#' * 60}")
        print(f"EXPERIMENT: {defaults['run_name']}")
        print(f"{'#' * 60}")

        result = run_full_pipeline(**defaults)
        all_results.append(result)

    # Print comparison
    print("\n\n" + "=" * 80)
    print("EXPERIMENT COMPARISON")
    print("=" * 80)
    print(f"{'Run Name':30s} {'Rank':>5} {'LR':>10} {'Epochs':>7} {'Accuracy':>10}")
    print("-" * 80)
    for r in sorted(all_results, key=lambda x: x["evaluation"]["accuracy"], reverse=True):
        cfg = r.get("config", {})
        print(
            f"{r['run_name']:30s} "
            f"{cfg.get('lora_rank', '?'):>5} "
            f"{cfg.get('learning_rate', '?'):>10} "
            f"{cfg.get('num_epochs', '?'):>7} "
            f"{r['evaluation']['accuracy']:>10.4f}"
        )

    return all_results
