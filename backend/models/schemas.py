"""
Pydantic schemas for API request/response payloads and internal job tracking.
"""
from pydantic import BaseModel, Field
from typing import Optional, List
from enum import Enum
from datetime import datetime


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


# ── Training ───────────────────────────────────────────────────────────
class TrainRequest(BaseModel):
    """Payload to kick off a LoRA fine-tuning run."""
    run_name: str = Field(..., description="Human-readable name for this run")
    lora_rank: int = Field(default=32, ge=1, le=32, description="LoRA rank (max 32)")
    lora_alpha: int = Field(default=32, ge=1, description="LoRA alpha scaling factor")
    learning_rate: float = Field(default=1e-4, gt=0, description="Learning rate")
    num_epochs: int = Field(default=3, ge=1, le=50, description="Number of training epochs")
    batch_size: int = Field(default=4, ge=1, description="Per-device batch size")
    max_seq_length: int = Field(default=8192, ge=128, le=8192)
    target_modules: List[str] = Field(
        default=["q_proj", "k_proj", "v_proj", "o_proj"],
        description="Transformer modules to attach LoRA adapters to"
    )
    prompt_template: str = Field(
        default="reasoning_v1",
        description="Prompt template key to use for formatting"
    )
    train_split_ratio: float = Field(default=0.9, ge=0.5, le=1.0)


class TrainResponse(BaseModel):
    job_id: str
    run_name: str
    status: JobStatus
    message: str


# ── Evaluation ─────────────────────────────────────────────────────────
class EvalRequest(BaseModel):
    adapter_path: str = Field(..., description="Path to the LoRA adapter directory")
    dataset: str = Field(default="test", description="'test' or 'train'")
    max_samples: Optional[int] = Field(default=None, description="Limit eval to N samples")


class EvalResult(BaseModel):
    job_id: str
    adapter_path: str
    accuracy: float
    total_samples: int
    correct: int
    status: JobStatus


# ── Job Tracking ───────────────────────────────────────────────────────
class JobInfo(BaseModel):
    job_id: str
    run_name: str
    status: JobStatus
    created_at: datetime
    updated_at: datetime
    config: Optional[dict] = None
    metrics: Optional[dict] = None
    error: Optional[str] = None


# ── Data Preview ───────────────────────────────────────────────────────
class DataSample(BaseModel):
    id: str
    prompt: str
    answer: Optional[str] = None


class DatasetInfo(BaseModel):
    name: str
    total_rows: int
    columns: List[str]
    sample_rows: List[DataSample]


# ── Leaderboard ────────────────────────────────────────────────────────
class LeaderboardEntry(BaseModel):
    rank: int
    run_name: str
    job_id: str
    accuracy: float
    lora_rank: int
    learning_rate: float
    epochs: int
    created_at: datetime


# ── Pipeline & Curation ────────────────────────────────────────────────
class DataPrepRequest(BaseModel):
    balance: bool = True
    samples_per_task: int = 2000
    prompt_template: str = "reasoning_v1"


class CurationRequest(BaseModel):
    verify_with_solver: bool = True
    remove_mismatches: bool = True
    balance_tasks: bool = True
    samples_per_task: int = 2000
    curriculum: str = "easy_first"


class BaselineRequest(BaseModel):
    max_samples: int = 100
    prompt_template: str = "reasoning_v1"


class CompetitionPipelineRequest(BaseModel):
    experiment_name: str = "competition_run_001"
    skip_phases: List[str] = []
    lora_rank: int = 32
    learning_rate: float = 2e-4


# ── Advanced Training ──────────────────────────────────────────────────
class UnslothTrainRequest(BaseModel):
    run_name: str = "unsloth_exp_001"
    lora_rank: int = Field(default=32, ge=1, le=32)
    lora_alpha: int = 32
    learning_rate: float = 2e-4
    num_epochs: int = 3
    batch_size: int = 2
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 8192
    load_in_4bit: bool = True
    prompt_template: str = "reasoning_v1"


class MultiStageSFTRequest(BaseModel):
    run_name: str = "multistage_sft_001"
    stages: List[str] = ["format_following", "reasoning_chain", "long_context"]
    lora_rank: int = Field(default=32, ge=1, le=32)
    lora_alpha: int = 64
    learning_rate: float = 2e-4
    max_steps: int = 5000
    batch_size: int = 4
    max_seq_length: int = 8192


class DPORequest(BaseModel):
    run_name: str = "dpo_exp_001"
    adapter_path: Optional[str] = None
    num_samples: int = 500
    learning_rate: float = 5e-5
    num_epochs: int = 1
    beta: float = 0.1


class RLVRRequest(BaseModel):
    run_name: str = "rlvr_exp_001"
    adapter_path: Optional[str] = None
    num_samples: int = 1000
    num_epochs: int = 1
    learning_rate: float = 1e-5
