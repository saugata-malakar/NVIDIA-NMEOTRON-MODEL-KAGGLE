"""
GPU detection, VRAM estimation, and environment verification utilities.
"""
import os
import sys
import subprocess
from typing import Dict, Optional, Tuple


def detect_gpu() -> Dict[str, any]:
    """Detect available GPU and return specs."""
    info = {
        "cuda_available": False,
        "device_count": 0,
        "devices": [],
        "recommended_mode": "cpu"
    }

    try:
        import torch
        info["cuda_available"] = torch.cuda.is_available()
        if info["cuda_available"]:
            info["device_count"] = torch.cuda.device_count()
            for i in range(info["device_count"]):
                props = torch.cuda.get_device_properties(i)
                vram_gb = round(props.total_mem / (1024**3), 1)
                info["devices"].append({
                    "index": i,
                    "name": props.name,
                    "vram_gb": vram_gb,
                    "compute_capability": f"{props.major}.{props.minor}"
                })
            # Determine recommended mode based on VRAM
            max_vram = max(d["vram_gb"] for d in info["devices"])
            if max_vram >= 60:
                info["recommended_mode"] = "full_bf16"
            elif max_vram >= 24:
                info["recommended_mode"] = "4bit_quantized"
            elif max_vram >= 16:
                info["recommended_mode"] = "4bit_small_batch"
            else:
                info["recommended_mode"] = "cpu_offload"
    except ImportError:
        pass

    return info


def get_optimal_training_config(vram_gb: float) -> Dict:
    """
    Return optimal training hyperparameters based on available VRAM.
    Covers RTX 4090 (24GB), A100 (40/80GB), and Blackwell G4 configs.
    """
    if vram_gb >= 60:
        # A100 80GB or Blackwell RTX PRO 6000
        return {
            "load_in_4bit": False,
            "dtype": "bfloat16",
            "batch_size": 8,
            "gradient_accumulation_steps": 2,
            "max_seq_length": 8192,
            "gradient_checkpointing": False,
        }
    elif vram_gb >= 40:
        # A100 40GB
        return {
            "load_in_4bit": False,
            "dtype": "bfloat16",
            "batch_size": 4,
            "gradient_accumulation_steps": 4,
            "max_seq_length": 8192,
            "gradient_checkpointing": True,
        }
    elif vram_gb >= 24:
        # RTX 4090 / RTX 3090
        return {
            "load_in_4bit": True,
            "dtype": "bfloat16",
            "batch_size": 2,
            "gradient_accumulation_steps": 8,
            "max_seq_length": 4096,
            "gradient_checkpointing": True,
        }
    else:
        # Fallback — aggressive quantization
        return {
            "load_in_4bit": True,
            "dtype": "float16",
            "batch_size": 1,
            "gradient_accumulation_steps": 16,
            "max_seq_length": 2048,
            "gradient_checkpointing": True,
        }


def verify_environment() -> Dict[str, str]:
    """
    Verify that all critical packages are installed and return versions.
    """
    packages = [
        "torch", "transformers", "peft", "trl", "datasets",
        "accelerate", "bitsandbytes", "vllm", "pandas", "fastapi"
    ]
    versions = {}
    for pkg in packages:
        try:
            mod = __import__(pkg)
            versions[pkg] = getattr(mod, "__version__", "installed")
        except ImportError:
            versions[pkg] = "NOT INSTALLED"
    return versions


def estimate_vram_usage(
    model_params_b: float = 30.0,
    lora_rank: int = 32,
    batch_size: int = 4,
    seq_length: int = 8192,
    quantized_4bit: bool = True
) -> Dict[str, float]:
    """
    Estimate VRAM usage for training.
    Returns estimates in GB.
    """
    # Base model memory
    if quantized_4bit:
        model_mem = model_params_b * 0.5  # ~0.5 bytes per param in 4-bit
    else:
        model_mem = model_params_b * 2.0  # 2 bytes per param in bf16

    # LoRA adapter memory (negligible compared to base)
    # Rough: 2 * rank * hidden_dim * num_layers * 2 bytes
    # For Nemotron-3-Nano-30B: hidden_dim ~= 4096, 52 layers, 4 target modules
    lora_mem = 2 * lora_rank * 4096 * 52 * 4 * 2 / (1024**3)

    # Activation memory (rough estimate)
    activation_mem = batch_size * seq_length * 4096 * 4 / (1024**3)

    # Optimizer states (AdamW: 2x params for momentum + variance, but only for LoRA)
    lora_params = 2 * lora_rank * 4096 * 52 * 4
    optimizer_mem = lora_params * 8 / (1024**3)  # 8 bytes per param for AdamW

    total = model_mem + lora_mem + activation_mem + optimizer_mem

    return {
        "model_gb": round(model_mem, 2),
        "lora_adapter_gb": round(lora_mem, 2),
        "activations_gb": round(activation_mem, 2),
        "optimizer_gb": round(optimizer_mem, 2),
        "total_estimated_gb": round(total, 2),
    }
