"""
Full competition pipeline orchestrator.
Implements the complete phased approach from the roadmap:
  Phase 1: Environment & Baseline
  Phase 2: Data Curation
  Phase 3: Multi-Stage SFT
  Phase 4: RLVR + RLHF
  Phase 5: Evaluation & Error Analysis
  Phase 6: Submission Optimization
"""
import os
import pandas as pd
from typing import Dict, Optional
from datetime import datetime
from backend.core.config import BASE_MODEL_NAME, TRAIN_CSV, TEST_CSV, ADAPTERS_DIR
from backend.core.config_manager import (
    PipelineConfig, SFTConfig, RLVRConfig, RLHFConfig,
    save_config, generate_default_configs,
)
from backend.ml_pipeline.experiment_tracker import ExperimentTracker


def run_competition_pipeline(
    config: Optional[PipelineConfig] = None,
    skip_phases: list = None,
) -> Dict:
    """
    Execute the full competition pipeline end-to-end.

    Phases:
      1. Environment verification & baseline
      2. Data curation (NeMo Curator pipeline)
      3. Multi-stage SFT (format → reasoning → long-context)
      4. RLVR (verifiable rewards) + optional RLHF (GenRM)
      5. Evaluation with detailed error analysis
      6. Submission packaging
    """
    if config is None:
        config = PipelineConfig()

    if skip_phases is None:
        skip_phases = []

    tracker = ExperimentTracker(
        experiment_name=config.experiment_name,
        use_wandb=False,
    )
    tracker.log_config({
        "base_model": config.base_model,
        "sft_lr": config.sft.learning_rate,
        "sft_epochs": config.sft.max_steps,
        "lora_rank": config.sft.lora.r,
        "lora_alpha": config.sft.lora.alpha,
    })

    results = {
        "experiment": config.experiment_name,
        "started_at": datetime.utcnow().isoformat(),
        "phases": {},
    }

    # ══════════════════════════════════════════════════════════════
    # PHASE 1: ENVIRONMENT & BASELINE
    # ══════════════════════════════════════════════════════════════
    if "baseline" not in skip_phases:
        print("\n" + "#" * 60)
        print("PHASE 1: ENVIRONMENT & BASELINE")
        print("#" * 60)

        from backend.core.gpu_utils import detect_gpu, verify_environment
        gpu_info = detect_gpu()
        env_info = verify_environment()
        print(f"  GPU: {gpu_info.get('devices', [{}])[0].get('name', 'None')}")
        print(f"  Mode: {gpu_info.get('recommended_mode', 'N/A')}")

        from backend.ml_pipeline.baseline import run_baseline_test
        baseline = run_baseline_test(max_samples=100, prompt_template="reasoning_v1")
        results["phases"]["baseline"] = {
            "accuracy": baseline["accuracy"],
            "correct": baseline["correct"],
            "total": baseline["total_samples"],
        }
        tracker.log_metrics({"baseline_accuracy": baseline["accuracy"]}, step=0)

    # ══════════════════════════════════════════════════════════════
    # PHASE 2: DATA CURATION
    # ══════════════════════════════════════════════════════════════
    if "data_curation" not in skip_phases:
        print("\n" + "#" * 60)
        print("PHASE 2: DATA CURATION")
        print("#" * 60)

        from backend.ml_pipeline.data_curator import run_curation_pipeline
        curated_df, curation_stats = run_curation_pipeline(
            verify_with_solver=True,
            remove_solver_mismatches=True,
            balance_tasks=True,
            samples_per_task=2000,
            curriculum="easy_first",
        )
        results["phases"]["data_curation"] = curation_stats
        tracker.log_metrics({"curated_samples": curation_stats["final_count"]}, step=1)

    # ══════════════════════════════════════════════════════════════
    # PHASE 3: MULTI-STAGE SFT
    # ══════════════════════════════════════════════════════════════
    if "sft" not in skip_phases:
        print("\n" + "#" * 60)
        print("PHASE 3: MULTI-STAGE SFT")
        print("#" * 60)

        from backend.ml_pipeline.multi_stage_sft import run_multi_stage_sft
        sft_adapters = run_multi_stage_sft(
            config=config.sft,
            stages=["format_following", "reasoning_chain", "long_context"],
        )
        results["phases"]["sft"] = {
            "adapters": sft_adapters,
            "final_adapter": list(sft_adapters.values())[-1],
        }
        tracker.log_artifact(
            "sft_adapter",
            list(sft_adapters.values())[-1],
            "model",
        )

    # ══════════════════════════════════════════════════════════════
    # PHASE 4: RLVR + RLHF
    # ══════════════════════════════════════════════════════════════
    if "rl" not in skip_phases:
        print("\n" + "#" * 60)
        print("PHASE 4: RL (RLVR + RLHF)")
        print("#" * 60)

        sft_adapter = results.get("phases", {}).get("sft", {}).get("final_adapter")

        # RLVR
        from backend.ml_pipeline.rl_trainer import train_rlvr
        rlvr_adapter = train_rlvr(
            run_name=f"{config.experiment_name}_rlvr",
            adapter_path=sft_adapter,
            num_samples=config.rlvr.num_rollouts,
            num_epochs=config.rlvr.ppo_epochs,
            learning_rate=config.rlvr.learning_rate,
        )

        # Optional RLHF / DPO
        from backend.ml_pipeline.rl_trainer import create_preference_pairs, train_dpo
        df = pd.read_csv(str(TRAIN_CSV))
        pref_df = create_preference_pairs(
            df, rlvr_adapter, config.rlhf.num_preference_pairs
        )
        rlhf_adapter = train_dpo(
            pref_df,
            adapter_path=rlvr_adapter,
            run_name=f"{config.experiment_name}_rlhf",
            learning_rate=config.rlhf.learning_rate,
            num_epochs=config.rlhf.num_epochs,
            beta=config.rlhf.dpo_beta,
        )

        results["phases"]["rl"] = {
            "rlvr_adapter": rlvr_adapter,
            "rlhf_adapter": rlhf_adapter,
            "final_adapter": rlhf_adapter,
        }

    # ══════════════════════════════════════════════════════════════
    # PHASE 5: EVALUATION & ERROR ANALYSIS
    # ══════════════════════════════════════════════════════════════
    if "evaluation" not in skip_phases:
        print("\n" + "#" * 60)
        print("PHASE 5: EVALUATION & ERROR ANALYSIS")
        print("#" * 60)

        # Determine which adapter to evaluate
        final_adapter = None
        for phase in ["rl", "sft"]:
            phase_data = results.get("phases", {}).get(phase, {})
            if "final_adapter" in phase_data:
                final_adapter = phase_data["final_adapter"]
                break

        if final_adapter:
            from backend.ml_pipeline.evaluate import run_evaluation
            eval_df = pd.read_csv(str(TRAIN_CSV)).head(500)
            accuracy, correct, total = run_evaluation(final_adapter, eval_df)

            results["phases"]["evaluation"] = {
                "adapter": final_adapter,
                "accuracy": accuracy,
                "correct": correct,
                "total": total,
            }
            tracker.log_metrics({"final_accuracy": accuracy}, step=5)

            # Run error analysis
            from backend.ml_pipeline.error_analyzer import ErrorAnalyzer
            analyzer = ErrorAnalyzer()
            # Would need predictions here — simplified for orchestration
            print(f"  Final accuracy: {accuracy:.4f} ({correct}/{total})")

    # ══════════════════════════════════════════════════════════════
    # PHASE 6: SUBMISSION
    # ══════════════════════════════════════════════════════════════
    if "submission" not in skip_phases:
        print("\n" + "#" * 60)
        print("PHASE 6: SUBMISSION PACKAGING")
        print("#" * 60)

        final_adapter = None
        for phase in ["rl", "sft"]:
            phase_data = results.get("phases", {}).get(phase, {})
            if "final_adapter" in phase_data:
                final_adapter = phase_data["final_adapter"]
                break

        if final_adapter:
            from backend.ml_pipeline.submission import create_submission_zip
            from backend.ml_pipeline.notebook_generator import (
                generate_kaggle_notebook, generate_writeup
            )

            zip_path = create_submission_zip(final_adapter, config.experiment_name)
            notebook_path = generate_kaggle_notebook(
                final_adapter, run_name=config.experiment_name
            )
            writeup_path = generate_writeup(
                config.experiment_name,
                results,
            )

            results["phases"]["submission"] = {
                "zip_path": zip_path,
                "notebook_path": notebook_path,
                "writeup_path": writeup_path,
            }

    # ══════════════════════════════════════════════════════════════
    # FINISH
    # ══════════════════════════════════════════════════════════════
    results["completed_at"] = datetime.utcnow().isoformat()

    eval_data = results.get("phases", {}).get("evaluation", {})
    summary = {
        "accuracy": eval_data.get("accuracy", 0),
        "correct": eval_data.get("correct", 0),
        "total": eval_data.get("total", 0),
    }
    tracker.finish(summary)

    print("\n" + "=" * 60)
    print(f"PIPELINE COMPLETE: {config.experiment_name}")
    print(f"  Final accuracy: {summary.get('accuracy', 'N/A')}")
    print("=" * 60)

    return results
