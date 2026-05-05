"""
Extended API routes exposing the full ML pipeline:
  - Baseline testing
  - Data preparation & analysis
  - Unsloth training
  - RL (DPO / RLVR)
  - Evaluation with detailed metrics
  - Submission packaging
  - Environment / GPU info
"""
from fastapi import APIRouter, BackgroundTasks, HTTPException
import uuid
from datetime import datetime
import pandas as pd
from typing import List, Dict, Optional
from pydantic import BaseModel, Field

from backend.models.schemas import (
    TrainRequest, TrainResponse,
    EvalRequest, EvalResult,
    JobStatus, JobInfo,
    DatasetInfo, DataSample,
    DataPrepRequest, BaselineRequest,
    UnslothTrainRequest, DPORequest,
    RLVRRequest, MultiStageSFTRequest,
    CurationRequest, CompetitionPipelineRequest
)
from backend.core.config import TRAIN_CSV, TEST_CSV

router = APIRouter()

# In-memory job storage
jobs_db: Dict[str, JobInfo] = {}


# ── Helper: background task wrapper ───────────────────────────────────

def _run_background(job_id: str, func, *args, **kwargs):
    jobs_db[job_id].status = JobStatus.RUNNING
    jobs_db[job_id].updated_at = datetime.utcnow()
    try:
        result = func(*args, **kwargs)
        jobs_db[job_id].status = JobStatus.COMPLETED
        jobs_db[job_id].metrics = result if isinstance(result, dict) else {"output_dir": str(result)}
    except Exception as e:
        jobs_db[job_id].status = JobStatus.FAILED
        jobs_db[job_id].error = str(e)
    finally:
        jobs_db[job_id].updated_at = datetime.utcnow()


def _create_job(run_name: str, config: dict = None) -> str:
    job_id = str(uuid.uuid4())
    jobs_db[job_id] = JobInfo(
        job_id=job_id,
        run_name=run_name,
        status=JobStatus.PENDING,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
        config=config,
    )
    return job_id


# ══════════════════════════════════════════════════════════════════════
# 1. ENVIRONMENT & GPU INFO
# ══════════════════════════════════════════════════════════════════════

@router.get("/environment")
async def get_environment():
    """Check installed packages and GPU availability."""
    from backend.core.gpu_utils import detect_gpu, verify_environment
    return {
        "gpu": detect_gpu(),
        "packages": verify_environment(),
    }


@router.get("/vram-estimate")
async def get_vram_estimate(
    lora_rank: int = 32,
    batch_size: int = 4,
    seq_length: int = 8192,
    quantized: bool = True,
):
    """Estimate VRAM usage for a given training configuration."""
    from backend.core.gpu_utils import estimate_vram_usage
    return estimate_vram_usage(
        lora_rank=lora_rank,
        batch_size=batch_size,
        seq_length=seq_length,
        quantized_4bit=quantized,
    )


# ══════════════════════════════════════════════════════════════════════
# 2. DATASET EXPLORATION & PREPARATION
# ══════════════════════════════════════════════════════════════════════

@router.get("/datasets/{name}", response_model=DatasetInfo)
async def get_dataset_info(name: str):
    """Preview a dataset (train or test)."""
    if name not in ["train", "test"]:
        raise HTTPException(status_code=400, detail="Dataset must be 'train' or 'test'")
    csv_path = TRAIN_CSV if name == "train" else TEST_CSV
    try:
        df = pd.read_csv(csv_path)
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail=f"{name}.csv not found")

    samples = []
    for _, row in df.head(5).iterrows():
        samples.append(DataSample(
            id=str(row["id"]),
            prompt=str(row["prompt"]),
            answer=str(row.get("answer", ""))
        ))
    return DatasetInfo(
        name=name,
        total_rows=len(df),
        columns=list(df.columns),
        sample_rows=samples,
    )


@router.get("/datasets/analyze")
async def analyze_dataset():
    """Analyze training dataset: task distribution, statistics."""
    from backend.ml_pipeline.data_prep import analyze_dataset
    return analyze_dataset()


@router.post("/data/prepare")
async def prepare_data(request: DataPrepRequest, background_tasks: BackgroundTasks):
    """Run the full data preparation pipeline."""
    from backend.ml_pipeline.data_prep import prepare_training_data
    job_id = _create_job("data_preparation", request.model_dump())
    background_tasks.add_task(
        _run_background, job_id, prepare_training_data,
        request.balance, request.samples_per_task, "jsonl", request.prompt_template,
    )
    return {"job_id": job_id, "status": "pending", "message": "Data preparation started."}


# ══════════════════════════════════════════════════════════════════════
# 3. BASELINE TESTING
# ══════════════════════════════════════════════════════════════════════

@router.post("/baseline/test")
async def run_baseline(request: BaselineRequest, background_tasks: BackgroundTasks):
    """Run zero-shot baseline evaluation on the base model (no LoRA)."""
    from backend.ml_pipeline.baseline import run_baseline_test
    job_id = _create_job("baseline_test", request.model_dump())
    background_tasks.add_task(
        _run_background, job_id, run_baseline_test,
        None, request.max_samples, request.prompt_template,
    )
    return {"job_id": job_id, "status": "pending", "message": "Baseline test started."}


@router.post("/baseline/compare-prompts")
async def compare_prompts(background_tasks: BackgroundTasks, max_samples: int = 50):
    """Compare different prompt templates on the base model."""
    from backend.ml_pipeline.baseline import compare_prompt_templates
    job_id = _create_job("prompt_comparison")
    background_tasks.add_task(
        _run_background, job_id, compare_prompt_templates, max_samples,
    )
    return {"job_id": job_id, "status": "pending", "message": "Prompt comparison started."}


# ══════════════════════════════════════════════════════════════════════
# 4. TRAINING (Standard LoRA + Unsloth)
# ══════════════════════════════════════════════════════════════════════

@router.post("/train", response_model=TrainResponse)
async def start_training(request: TrainRequest, background_tasks: BackgroundTasks):
    """Launch a standard LoRA fine-tuning run via HF Transformers."""
    from backend.ml_pipeline.train import train_lora
    job_id = _create_job(request.run_name, request.model_dump())
    background_tasks.add_task(_run_background, job_id, train_lora, request)
    return TrainResponse(
        job_id=job_id,
        run_name=request.run_name,
        status=JobStatus.PENDING,
        message="Training job started.",
    )


@router.post("/train/unsloth")
async def start_unsloth_training(request: UnslothTrainRequest, background_tasks: BackgroundTasks):
    """Launch an Unsloth-optimized LoRA training run (2-5x faster)."""
    from backend.ml_pipeline.unsloth_trainer import train_with_unsloth
    job_id = _create_job(request.run_name, request.model_dump())
    background_tasks.add_task(
        _run_background, job_id, train_with_unsloth,
        request.run_name, request.lora_rank, request.lora_alpha,
        request.learning_rate, request.num_epochs, request.batch_size,
        request.gradient_accumulation_steps, request.max_seq_length,
        request.load_in_4bit, request.prompt_template,
    )
    return {"job_id": job_id, "status": "pending", "message": "Unsloth training started."}


# ══════════════════════════════════════════════════════════════════════
# 5. RL TRAINING (DPO + RLVR)
# ══════════════════════════════════════════════════════════════════════

@router.post("/train/dpo")
async def start_dpo_training(request: DPORequest, background_tasks: BackgroundTasks):
    """Launch DPO training using generated preference pairs."""
    from backend.ml_pipeline.rl_trainer import create_preference_pairs, train_dpo

    job_id = _create_job(request.run_name, request.model_dump())

    async def dpo_pipeline():
        df = pd.read_csv(str(TRAIN_CSV))
        pref_df = create_preference_pairs(df, request.adapter_path, request.num_samples)
        return train_dpo(
            pref_df, request.adapter_path, request.run_name,
            request.learning_rate, request.num_epochs, request.beta,
        )

    background_tasks.add_task(_run_background, job_id, dpo_pipeline)
    return {"job_id": job_id, "status": "pending", "message": "DPO training started."}


@router.post("/train/rlvr")
async def start_rlvr_training(request: RLVRRequest, background_tasks: BackgroundTasks):
    """Launch RLVR (RL with Verifiable Rewards) training."""
    from backend.ml_pipeline.rl_trainer import train_rlvr
    job_id = _create_job(request.run_name, request.model_dump())
    background_tasks.add_task(
        _run_background, job_id, train_rlvr,
        request.run_name, request.adapter_path,
        request.num_samples, request.num_epochs, request.learning_rate,
    )
    return {"job_id": job_id, "status": "pending", "message": "RLVR training started."}


# ══════════════════════════════════════════════════════════════════════
# 6. EVALUATION
# ══════════════════════════════════════════════════════════════════════

@router.post("/evaluate", response_model=EvalResult)
async def start_evaluation(request: EvalRequest, background_tasks: BackgroundTasks):
    """Run vLLM evaluation with a LoRA adapter."""
    job_id = _create_job(f"eval_{request.adapter_path.split('/')[-1]}", request.model_dump())

    def eval_task():
        from backend.ml_pipeline.evaluate import run_evaluation
        csv_path = TRAIN_CSV if request.dataset == "train" else TEST_CSV
        df = pd.read_csv(csv_path)
        if request.max_samples:
            df = df.head(request.max_samples)
        acc, correct, total = run_evaluation(request.adapter_path, df)
        return {"accuracy": acc, "correct": correct, "total": total}

    background_tasks.add_task(_run_background, job_id, eval_task)
    return EvalResult(
        job_id=job_id,
        adapter_path=request.adapter_path,
        accuracy=0.0, total_samples=0, correct=0,
        status=JobStatus.PENDING,
    )


# ══════════════════════════════════════════════════════════════════════
# 7. SUBMISSION PACKAGING
# ══════════════════════════════════════════════════════════════════════

@router.post("/submission/create")
async def create_submission(adapter_dir: str):
    """Validate and package a LoRA adapter into submission.zip."""
    from backend.ml_pipeline.submission import create_submission_zip
    try:
        zip_path = create_submission_zip(adapter_dir)
        return {"status": "success", "zip_path": zip_path}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/submission/validate")
async def validate_submission(adapter_dir: str):
    """Validate an adapter directory for submission readiness."""
    from backend.ml_pipeline.submission import validate_adapter
    return validate_adapter(adapter_dir)


@router.get("/adapters")
async def list_adapters():
    """List all available trained LoRA adapters."""
    from backend.ml_pipeline.submission import list_available_adapters
    return list_available_adapters()


@router.get("/submissions")
async def list_all_submissions():
    """List all generated submission zip files."""
    from backend.ml_pipeline.submission import list_submissions
    return list_submissions()


# ══════════════════════════════════════════════════════════════════════
# 8. MULTI-STAGE SFT
# ══════════════════════════════════════════════════════════════════════

@router.post("/train/multi-stage-sft")
async def start_multi_stage_sft(request: MultiStageSFTRequest, background_tasks: BackgroundTasks):
    """Launch multi-stage SFT (format → reasoning → long-context)."""
    from backend.ml_pipeline.multi_stage_sft import run_multi_stage_sft
    from backend.core.config_manager import SFTConfig, LoRAConfig

    config = SFTConfig(
        run_name=request.run_name,
        max_steps=request.max_steps,
        batch_size=request.batch_size,
        learning_rate=request.learning_rate,
        max_seq_length=request.max_seq_length,
        lora=LoRAConfig(r=request.lora_rank, alpha=request.lora_alpha),
    )

    job_id = _create_job(request.run_name, request.model_dump())
    background_tasks.add_task(
        _run_background, job_id, run_multi_stage_sft, config, request.stages,
    )
    return {"job_id": job_id, "status": "pending", "message": "Multi-stage SFT started."}


# ══════════════════════════════════════════════════════════════════════
# 9. DATA CURATION (NeMo Curator)
# ══════════════════════════════════════════════════════════════════════

@router.post("/data/curate")
async def run_curation(request: CurationRequest, background_tasks: BackgroundTasks):
    """Run production-grade NeMo Curator data pipeline."""
    from backend.ml_pipeline.data_curator import run_curation_pipeline
    job_id = _create_job("data_curation", request.model_dump())

    def curation_task():
        _, stats = run_curation_pipeline(
            verify_with_solver=request.verify_with_solver,
            remove_solver_mismatches=request.remove_mismatches,
            balance_tasks=request.balance_tasks,
            samples_per_task=request.samples_per_task,
            curriculum=request.curriculum,
        )
        return stats

    background_tasks.add_task(_run_background, job_id, curation_task)
    return {"job_id": job_id, "status": "pending", "message": "Data curation started."}


# ══════════════════════════════════════════════════════════════════════
# 10. FULL COMPETITION PIPELINE
# ══════════════════════════════════════════════════════════════════════

@router.post("/pipeline/run")
async def run_pipeline(request: CompetitionPipelineRequest, background_tasks: BackgroundTasks):
    """Execute the full 6-phase competition pipeline end-to-end."""
    from backend.ml_pipeline.competition_pipeline import run_competition_pipeline
    from backend.core.config_manager import PipelineConfig, SFTConfig, LoRAConfig

    config = PipelineConfig(
        experiment_name=request.experiment_name,
        sft=SFTConfig(
            run_name=request.experiment_name,
            learning_rate=request.learning_rate,
            lora=LoRAConfig(r=request.lora_rank),
        ),
    )

    job_id = _create_job(request.experiment_name, request.model_dump())
    background_tasks.add_task(
        _run_background, job_id, run_competition_pipeline,
        config, request.skip_phases,
    )
    return {"job_id": job_id, "status": "pending", "message": "Competition pipeline started."}


# ══════════════════════════════════════════════════════════════════════
# 11. EXPERIMENT TRACKING
# ══════════════════════════════════════════════════════════════════════

@router.get("/experiments")
async def get_experiments():
    """List all tracked experiments."""
    from backend.ml_pipeline.experiment_tracker import list_experiments
    return list_experiments()


@router.get("/experiments/compare")
async def compare_experiments_endpoint(names: Optional[str] = None):
    """Compare experiments. Pass comma-separated names."""
    from backend.ml_pipeline.experiment_tracker import compare_experiments
    name_list = names.split(",") if names else None
    return compare_experiments(name_list)


# ══════════════════════════════════════════════════════════════════════
# 12. CONFIG MANAGEMENT
# ══════════════════════════════════════════════════════════════════════

@router.post("/configs/generate-defaults")
async def gen_default_configs():
    """Generate default config files for all pipeline phases."""
    from backend.core.config_manager import generate_default_configs
    names = generate_default_configs()
    return {"status": "success", "configs": names}


# ══════════════════════════════════════════════════════════════════════
# 13. NOTEBOOK & WRITEUP GENERATION
# ══════════════════════════════════════════════════════════════════════

@router.post("/notebook/generate")
async def generate_notebook(adapter_dir: str, run_name: str = "submission"):
    """Generate a Kaggle-compatible submission notebook."""
    from backend.ml_pipeline.notebook_generator import generate_kaggle_notebook
    path = generate_kaggle_notebook(adapter_dir, run_name=run_name)
    return {"status": "success", "notebook_path": path}


# ══════════════════════════════════════════════════════════════════════
# 14. JOB MANAGEMENT
# ══════════════════════════════════════════════════════════════════════

@router.get("/jobs", response_model=List[JobInfo])
async def list_jobs():
    """List all jobs (training, eval, data prep, etc.)."""
    return list(jobs_db.values())


@router.get("/jobs/{job_id}", response_model=JobInfo)
async def get_job_status(job_id: str):
    """Get status and results of a specific job."""
    if job_id not in jobs_db:
        raise HTTPException(status_code=404, detail="Job not found")
    return jobs_db[job_id]
