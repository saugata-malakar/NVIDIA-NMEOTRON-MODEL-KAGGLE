"""
Unsloth-optimized LoRA training pipeline for Nemotron-3-Nano-30B.
Unsloth provides 2-5x speedup over standard HF training by patching
attention kernels and using optimized gradient checkpointing.
"""
import os
import torch
from typing import Optional, Dict
from backend.core.config import (
    BASE_MODEL_NAME, ADAPTERS_DIR, TRAIN_CSV
)
from backend.ml_pipeline.model_loader import load_unsloth_model, apply_unsloth_lora
from backend.ml_pipeline.data_loader import load_data, prepare_hf_dataset
from backend.ml_pipeline.utils import format_training_example
from backend.models.schemas import TrainRequest


def train_with_unsloth(
    run_name: str = "unsloth_exp_001",
    lora_rank: int = 32,
    lora_alpha: int = 32,
    learning_rate: float = 2e-4,
    num_epochs: int = 3,
    batch_size: int = 2,
    gradient_accumulation_steps: int = 4,
    max_seq_length: int = 8192,
    load_in_4bit: bool = True,
    prompt_template: str = "reasoning_v1",
    train_split_ratio: float = 0.9,
) -> str:
    """
    Full Unsloth-optimized LoRA training pipeline.
    Optimized for RTX 4090 (24GB) with 4-bit quantization.
    """
    output_dir = os.path.join(str(ADAPTERS_DIR), run_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"[Unsloth] Loading model: {BASE_MODEL_NAME}")
    model, tokenizer = load_unsloth_model(
        model_name=BASE_MODEL_NAME,
        max_seq_length=max_seq_length,
        load_in_4bit=load_in_4bit,
    )

    print(f"[Unsloth] Applying LoRA (r={lora_rank}, alpha={lora_alpha})")
    model = apply_unsloth_lora(
        model,
        r=lora_rank,
        lora_alpha=lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0.05,
    )

    # Print trainable params
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Unsloth] Trainable: {trainable_params:,} / {total_params:,} "
          f"({100 * trainable_params / total_params:.2f}%)")

    # Load and prepare data
    import pandas as pd
    df = pd.read_csv(str(TRAIN_CSV))
    hf_dataset = prepare_hf_dataset(df, train_split_ratio)

    def formatting_func(examples):
        output_texts = []
        for i in range(len(examples["prompt"])):
            text = format_training_example(
                raw_prompt=examples["prompt"][i],
                answer=str(examples["answer"][i]),
                template_key=prompt_template,
            )
            output_texts.append(text)
        return output_texts

    # Training
    from trl import SFTTrainer
    from transformers import TrainingArguments

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        logging_steps=10,
        save_strategy="epoch",
        evaluation_strategy="steps" if train_split_ratio < 1.0 else "no",
        eval_steps=100,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",  # Unsloth-compatible optimizer
        bf16=True,
        max_grad_norm=0.3,
        report_to="none",
        seed=42,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=hf_dataset["train"],
        eval_dataset=hf_dataset.get("validation", None),
        max_seq_length=max_seq_length,
        args=training_args,
        formatting_func=formatting_func,
        packing=True,  # Unsloth packing for efficiency
    )

    print("[Unsloth] Starting training...")
    trainer.train()

    print(f"[Unsloth] Saving adapter to {output_dir}")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    return output_dir


def train_with_unsloth_from_jsonl(
    jsonl_path: str,
    run_name: str = "unsloth_curated_001",
    lora_rank: int = 32,
    learning_rate: float = 2e-4,
    num_epochs: int = 3,
    batch_size: int = 2,
    max_seq_length: int = 8192,
) -> str:
    """
    Train from a pre-curated JSONL file (output of data_prep pipeline).
    Each line should have {"text": "..."} format.
    """
    from datasets import load_dataset

    output_dir = os.path.join(str(ADAPTERS_DIR), run_name)
    os.makedirs(output_dir, exist_ok=True)

    model, tokenizer = load_unsloth_model(
        model_name=BASE_MODEL_NAME,
        max_seq_length=max_seq_length,
        load_in_4bit=True,
    )

    model = apply_unsloth_lora(model, r=lora_rank, lora_alpha=lora_rank)

    dataset = load_dataset("json", data_files=jsonl_path, split="train")

    from trl import SFTTrainer
    from transformers import TrainingArguments

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        dataset_text_field="text",
        max_seq_length=max_seq_length,
        args=TrainingArguments(
            output_dir=output_dir,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=4,
            learning_rate=learning_rate,
            num_train_epochs=num_epochs,
            logging_steps=10,
            save_strategy="epoch",
            warmup_ratio=0.03,
            lr_scheduler_type="cosine",
            optim="adamw_8bit",
            bf16=True,
            report_to="none",
        ),
        packing=True,
    )

    trainer.train()
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    return output_dir
