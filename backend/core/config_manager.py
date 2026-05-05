"""
YAML-based configuration management matching NeMo-style configs.
Supports hierarchical configs for SFT, RL, and evaluation runs.
"""
import os
import json
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, field, asdict
from backend.core.config import (
    BASE_MODEL_NAME, ADAPTERS_DIR, TRAIN_CSV, TEST_CSV, BASE_DIR
)

CONFIGS_DIR = BASE_DIR / "configs"
CONFIGS_DIR.mkdir(exist_ok=True)


@dataclass
class LoRAConfig:
    """LoRA adapter configuration matching competition constraints."""
    r: int = 32
    alpha: int = 64
    target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"
    ])
    dropout: float = 0.1
    bias: str = "none"
    task_type: str = "CAUSAL_LM"


@dataclass
class SFTConfig:
    """Supervised Fine-Tuning configuration."""
    run_name: str = "sft_run_001"
    max_steps: int = 5000
    batch_size: int = 4
    gradient_accumulation_steps: int = 8
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    lr_scheduler: str = "cosine"
    max_seq_length: int = 8192
    bf16: bool = True
    gradient_checkpointing: bool = True
    load_in_4bit: bool = True
    logging_steps: int = 10
    save_strategy: str = "steps"
    save_steps: int = 500
    eval_steps: int = 100
    lora: LoRAConfig = field(default_factory=LoRAConfig)
    prompt_template: str = "reasoning_v1"


@dataclass
class RLVRConfig:
    """RLVR (RL with Verifiable Rewards) configuration."""
    run_name: str = "rlvr_run_001"
    base_adapter: Optional[str] = None  # Path to SFT adapter to start from
    short_max_tokens: int = 512
    long_max_tokens: int = 7680
    format_reward_weight: float = 2.0
    accuracy_reward_weight: float = 3.0
    length_penalty_threshold: int = 4000
    ppo_epochs: int = 4
    batch_size: int = 4
    mini_batch_size: int = 2
    learning_rate: float = 1e-5
    kl_coeff: float = 0.05
    num_rollouts: int = 1000
    lora: LoRAConfig = field(default_factory=LoRAConfig)


@dataclass
class RLHFConfig:
    """RLHF with GenRM configuration."""
    run_name: str = "rlhf_run_001"
    base_adapter: Optional[str] = None
    reward_model: str = "nvidia/Nemotron-4-Reward"
    dpo_beta: float = 0.1
    num_preference_pairs: int = 2000
    learning_rate: float = 5e-5
    num_epochs: int = 1
    lora: LoRAConfig = field(default_factory=LoRAConfig)


@dataclass
class EvalConfig:
    """Evaluation configuration matching Kaggle metric exactly."""
    max_tokens: int = 7680
    temperature: float = 0.0
    top_p: float = 1.0
    max_model_len: int = 8192
    gpu_memory_utilization: float = 0.85
    max_num_seqs: int = 64
    rel_tolerance: float = 0.01


@dataclass
class PipelineConfig:
    """Full pipeline configuration."""
    experiment_name: str = "nemotron_experiment_001"
    base_model: str = BASE_MODEL_NAME
    data_path: str = str(TRAIN_CSV)
    test_path: str = str(TEST_CSV)
    output_dir: str = str(ADAPTERS_DIR)
    sft: SFTConfig = field(default_factory=SFTConfig)
    rlvr: RLVRConfig = field(default_factory=RLVRConfig)
    rlhf: RLHFConfig = field(default_factory=RLHFConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    phases: list = field(default_factory=lambda: [
        "data_curation", "sft_stage1", "sft_stage2", "sft_stage3",
        "rlvr", "rlhf", "evaluation", "submission"
    ])


def save_config(config: Any, name: str) -> str:
    """Save a config to JSON file."""
    path = str(CONFIGS_DIR / f"{name}.json")
    with open(path, "w") as f:
        json.dump(asdict(config), f, indent=2, default=str)
    print(f"[Config] Saved: {path}")
    return path


def load_config(name: str, config_class: type = PipelineConfig) -> Any:
    """Load a config from JSON file."""
    path = str(CONFIGS_DIR / f"{name}.json")
    with open(path, "r") as f:
        data = json.load(f)
    # Reconstruct nested dataclasses
    if config_class == PipelineConfig:
        data["sft"] = SFTConfig(**{**data.get("sft", {}), "lora": LoRAConfig(**data.get("sft", {}).get("lora", {}))})
        data["rlvr"] = RLVRConfig(**{**data.get("rlvr", {}), "lora": LoRAConfig(**data.get("rlvr", {}).get("lora", {}))})
        data["rlhf"] = RLHFConfig(**{**data.get("rlhf", {}), "lora": LoRAConfig(**data.get("rlhf", {}).get("lora", {}))})
        data["eval"] = EvalConfig(**data.get("eval", {}))
    return config_class(**data)


def generate_default_configs():
    """Generate default config files for all pipeline phases."""
    configs = {
        "pipeline_default": PipelineConfig(),
        "sft_competition": SFTConfig(
            run_name="sft_competition",
            max_steps=5000,
            learning_rate=2e-4,
            lora=LoRAConfig(r=32, alpha=64),
        ),
        "rlvr_competition": RLVRConfig(
            run_name="rlvr_competition",
            format_reward_weight=2.0,
            accuracy_reward_weight=3.0,
        ),
        "rlhf_competition": RLHFConfig(
            run_name="rlhf_competition",
            num_preference_pairs=2000,
        ),
    }

    for name, config in configs.items():
        save_config(config, name)

    print(f"[Config] Generated {len(configs)} default configs in {CONFIGS_DIR}")
    return list(configs.keys())
