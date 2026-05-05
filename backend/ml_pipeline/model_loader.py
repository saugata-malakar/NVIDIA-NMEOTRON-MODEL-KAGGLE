"""
Model loading utilities supporting multiple backends:
  - Hugging Face Transformers (standard)
  - Unsloth (optimized LoRA training)
  - vLLM (high-throughput inference)
"""
import torch
from typing import Tuple, Optional, Any
from backend.core.config import BASE_MODEL_NAME, VLLM_GPU_MEMORY_UTILIZATION, VLLM_MAX_MODEL_LEN


# ── Hugging Face Standard Loader ──────────────────────────────────────

def load_hf_model(
    model_name: str = BASE_MODEL_NAME,
    load_in_4bit: bool = True,
    dtype: str = "bfloat16"
) -> Tuple[Any, Any]:
    """
    Load model and tokenizer via Hugging Face Transformers.
    Supports 4-bit quantization via bitsandbytes for 24GB GPUs.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16

    if load_in_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch_dtype,
            trust_remote_code=True,
        )

    return model, tokenizer


# ── Unsloth Optimized Loader ──────────────────────────────────────────

def load_unsloth_model(
    model_name: str = BASE_MODEL_NAME,
    max_seq_length: int = 8192,
    load_in_4bit: bool = True,
) -> Tuple[Any, Any]:
    """
    Load model via Unsloth for 2-5x faster LoRA fine-tuning.
    Unsloth patches attention kernels for speed on consumer GPUs.
    """
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
        load_in_4bit=load_in_4bit,
    )

    return model, tokenizer


def apply_unsloth_lora(
    model: Any,
    r: int = 32,
    lora_alpha: int = 32,
    target_modules: list = None,
    lora_dropout: float = 0.05,
) -> Any:
    """
    Apply LoRA adapters via Unsloth's optimized path.
    """
    from unsloth import FastLanguageModel

    if target_modules is None:
        target_modules = [
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
        ]

    model = FastLanguageModel.get_peft_model(
        model,
        r=r,
        lora_alpha=lora_alpha,
        target_modules=target_modules,
        lora_dropout=lora_dropout,
        bias="none",
        use_gradient_checkpointing="unsloth",  # Unsloth's optimized GC
    )

    return model


# ── vLLM Inference Loader ─────────────────────────────────────────────

def load_vllm_engine(
    model_name: str = BASE_MODEL_NAME,
    adapter_path: Optional[str] = None,
) -> Any:
    """
    Initialize vLLM engine for high-throughput inference.
    Optionally loads a LoRA adapter for evaluation.
    """
    from vllm import LLM

    llm = LLM(
        model=model_name,
        enable_lora=adapter_path is not None,
        max_lora_rank=32,
        max_model_len=VLLM_MAX_MODEL_LEN,
        gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION,
        trust_remote_code=True,
    )

    return llm
