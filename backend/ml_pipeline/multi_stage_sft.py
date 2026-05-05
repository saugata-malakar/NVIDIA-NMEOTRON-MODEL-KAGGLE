"""
Multi-stage Supervised Fine-Tuning pipeline for Nemotron-3-Nano-30B.

Implements the 3-stage SFT approach from the Nano3 Training Recipe:
  Stage 1.1: Format following (\\boxed{} extraction)
  Stage 1.2: Reasoning chain generation
  Stage 1.3: Long-context (>4k tokens)

Each stage builds on the adapter from the previous stage.
"""
import os
import torch
import pandas as pd
from typing import Optional, Dict, List
from pathlib import Path
from backend.core.config import BASE_MODEL_NAME, ADAPTERS_DIR, TRAIN_CSV
from backend.core.config_manager import SFTConfig, LoRAConfig
from backend.ml_pipeline.data_prep import (
    classify_task, filter_by_quality, create_balanced_dataset
)
from backend.ml_pipeline.utils import format_training_example


# ══════════════════════════════════════════════════════════════════════
# STAGE 1.1: FORMAT FOLLOWING
# ══════════════════════════════════════════════════════════════════════

def prepare_format_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare data emphasizing proper \\boxed{} formatting.
    Focus: the model MUST learn to wrap its answer in \\boxed{}.
    """
    # Use short, simple examples where format is critical
    df = df.copy()
    df["task_type"] = df["prompt"].apply(classify_task)

    # Prioritize tasks with clear single answers
    easy_tasks = ["numeral_conversion", "unit_conversion", "gravity"]
    format_df = df[df["task_type"].isin(easy_tasks)]

    # Also include some from harder categories for coverage
    hard_df = df[~df["task_type"].isin(easy_tasks)].sample(
        n=min(1000, len(df[~df["task_type"].isin(easy_tasks)])),
        random_state=42
    )

    result = pd.concat([format_df, hard_df], ignore_index=True)
    return result.sample(frac=1, random_state=42).reset_index(drop=True)


def create_format_training_examples(df: pd.DataFrame) -> List[Dict]:
    """
    Create training examples that strongly reinforce \\boxed{} format.
    Response pattern: brief reasoning → \\boxed{answer}
    """
    examples = []
    for _, row in df.iterrows():
        prompt = row["prompt"]
        answer = str(row["answer"])

        # Short, format-focused response
        response = (
            f"Let me solve this.\n\n"
            f"The answer is \\boxed{{{answer}}}"
        )

        examples.append({
            "prompt": prompt,
            "response": response,
            "stage": "format_following",
        })

    return examples


# ══════════════════════════════════════════════════════════════════════
# STAGE 1.2: REASONING CHAIN GENERATION
# ══════════════════════════════════════════════════════════════════════

def prepare_reasoning_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepare data for reasoning chain training.
    Focus: detailed step-by-step reasoning before the answer.
    """
    df = df.copy()
    df["task_type"] = df["prompt"].apply(classify_task)

    # All task types need reasoning chains
    return create_balanced_dataset(df, samples_per_task=2000)


def create_reasoning_training_examples(df: pd.DataFrame) -> List[Dict]:
    """
    Create training examples with detailed reasoning chains.
    Uses task-specific reasoning templates.
    """
    examples = []

    for _, row in df.iterrows():
        prompt = row["prompt"]
        answer = str(row["answer"])
        task_type = classify_task(prompt)

        # Task-specific reasoning chain
        if task_type == "numeral_conversion":
            response = _numeral_reasoning(prompt, answer)
        elif task_type == "unit_conversion":
            response = _unit_reasoning(prompt, answer)
        elif task_type == "gravity":
            response = _gravity_reasoning(prompt, answer)
        elif task_type == "encryption":
            response = _encryption_reasoning(prompt, answer)
        elif task_type == "bit_manipulation":
            response = _bit_reasoning(prompt, answer)
        else:
            response = _generic_reasoning(prompt, answer)

        examples.append({
            "prompt": prompt,
            "response": response,
            "stage": "reasoning_chain",
        })

    return examples


def _numeral_reasoning(prompt: str, answer: str) -> str:
    return (
        "I need to identify the numeral system being used.\n\n"
        "Looking at the examples, I can see these are Roman numerals:\n"
        "- I=1, V=5, X=10, L=50, C=100, D=500, M=1000\n"
        "- Subtractive notation: IV=4, IX=9, XL=40, XC=90, CD=400, CM=900\n\n"
        f"Converting the target number step by step.\n\n"
        f"The answer is \\boxed{{{answer}}}"
    )


def _unit_reasoning(prompt: str, answer: str) -> str:
    return (
        "I need to find the conversion factor from the examples.\n\n"
        "Computing the ratio output/input for each example to find the factor.\n"
        "Taking the average of all computed ratios for accuracy.\n\n"
        "Applying this factor to the target measurement.\n\n"
        f"The answer is \\boxed{{{answer}}}"
    )


def _gravity_reasoning(prompt: str, answer: str) -> str:
    return (
        "Using the formula d = 0.5 × g × t²\n\n"
        "From each example, I can derive g = 2d/t²\n"
        "Computing g from each observation and taking the average.\n\n"
        "For the target time t, the distance is d = 0.5 × g_avg × t²\n\n"
        f"The answer is \\boxed{{{answer}}}"
    )


def _encryption_reasoning(prompt: str, answer: str) -> str:
    return (
        "This is a substitution cipher. I need to build a character mapping.\n\n"
        "Aligning each encrypted word with its decrypted counterpart from the examples.\n"
        "Building a letter-by-letter substitution table.\n\n"
        "Applying the mapping to decrypt the target text.\n\n"
        f"The answer is \\boxed{{{answer}}}"
    )


def _bit_reasoning(prompt: str, answer: str) -> str:
    return (
        "I need to identify the bit transformation rule.\n\n"
        "Examining the input→output examples for patterns:\n"
        "- Checking bitwise NOT, XOR with constant, rotations, shifts\n"
        "- Testing compound operations (e.g., rotate then XOR)\n\n"
        "Applying the identified rule to the target input.\n\n"
        f"The answer is \\boxed{{{answer}}}"
    )


def _generic_reasoning(prompt: str, answer: str) -> str:
    return (
        "Let me analyze this step by step.\n\n"
        "First, I'll examine the provided examples to identify the pattern.\n"
        "Then I'll verify my understanding against multiple examples.\n"
        "Finally, I'll apply the pattern to the target.\n\n"
        f"After careful analysis, the answer is \\boxed{{{answer}}}"
    )


# ══════════════════════════════════════════════════════════════════════
# STAGE 1.3: LONG-CONTEXT ADAPTATION
# ══════════════════════════════════════════════════════════════════════

def prepare_long_context_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Select examples with longer prompts (>2k chars) for long-context training.
    Helps prevent degradation on complex, verbose prompts.
    """
    df = df.copy()
    df["prompt_len"] = df["prompt"].str.len()

    # Select longer prompts
    long_df = df[df["prompt_len"] > 2000]

    # Also include some shorter ones to prevent catastrophic forgetting
    short_df = df[df["prompt_len"] <= 2000].sample(
        n=min(2000, len(df[df["prompt_len"] <= 2000])),
        random_state=42
    )

    result = pd.concat([long_df, short_df], ignore_index=True)
    return result.drop(columns=["prompt_len"]).sample(
        frac=1, random_state=42
    ).reset_index(drop=True)


# ══════════════════════════════════════════════════════════════════════
# UNIFIED MULTI-STAGE SFT TRAINER
# ══════════════════════════════════════════════════════════════════════

def run_multi_stage_sft(
    config: Optional[SFTConfig] = None,
    stages: List[str] = None,
) -> Dict[str, str]:
    """
    Run the complete multi-stage SFT pipeline.

    Returns dict mapping stage name → adapter directory.
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
    from peft import LoraConfig as PeftLoraConfig, get_peft_model, PeftModel
    from trl import SFTTrainer
    from datasets import Dataset

    if config is None:
        config = SFTConfig()

    if stages is None:
        stages = ["format_following", "reasoning_chain", "long_context"]

    df = pd.read_csv(str(TRAIN_CSV))
    df = filter_by_quality(df)

    adapters = {}
    prev_adapter = None

    for stage_name in stages:
        print(f"\n{'=' * 60}")
        print(f"MULTI-STAGE SFT — Stage: {stage_name}")
        print(f"{'=' * 60}")

        stage_dir = os.path.join(str(ADAPTERS_DIR), f"{config.run_name}_{stage_name}")
        os.makedirs(stage_dir, exist_ok=True)

        # Prepare stage-specific data
        if stage_name == "format_following":
            stage_df = prepare_format_data(df)
            examples = create_format_training_examples(stage_df)
        elif stage_name == "reasoning_chain":
            stage_df = prepare_reasoning_data(df)
            examples = create_reasoning_training_examples(stage_df)
        elif stage_name == "long_context":
            stage_df = prepare_long_context_data(df)
            examples = create_reasoning_training_examples(stage_df)
        else:
            raise ValueError(f"Unknown stage: {stage_name}")

        print(f"  Data samples: {len(examples)}")

        # Create HF dataset
        def formatting_func(example):
            texts = []
            for i in range(len(example["prompt"])):
                text = format_training_example(
                    raw_prompt=example["prompt"][i],
                    answer=example["response"][i],
                    template_key=config.prompt_template,
                )
                texts.append(text)
            return texts

        examples_df = pd.DataFrame(examples)
        hf_dataset = Dataset.from_pandas(examples_df)

        # Load model
        print(f"  Loading model: {BASE_MODEL_NAME}")
        tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL_NAME,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        # If previous stage adapter exists, load and merge it
        if prev_adapter:
            print(f"  Loading previous adapter: {prev_adapter}")
            model = PeftModel.from_pretrained(model, prev_adapter)
            model = model.merge_and_unload()

        # Apply fresh LoRA
        peft_config = PeftLoraConfig(
            r=config.lora.r,
            lora_alpha=config.lora.alpha,
            target_modules=config.lora.target_modules,
            lora_dropout=config.lora.dropout,
            bias=config.lora.bias,
            task_type=config.lora.task_type,
        )

        model = get_peft_model(model, peft_config)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

        # Adjust steps for each stage
        stage_steps = {
            "format_following": min(1000, config.max_steps // 3),
            "reasoning_chain": min(3000, config.max_steps),
            "long_context": min(1000, config.max_steps // 3),
        }

        training_args = TrainingArguments(
            output_dir=stage_dir,
            max_steps=stage_steps.get(stage_name, config.max_steps),
            per_device_train_batch_size=config.batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            learning_rate=config.learning_rate,
            warmup_ratio=config.warmup_ratio,
            weight_decay=config.weight_decay,
            lr_scheduler_type=config.lr_scheduler,
            bf16=config.bf16,
            logging_steps=config.logging_steps,
            save_strategy="steps",
            save_steps=config.save_steps,
            gradient_checkpointing=config.gradient_checkpointing,
            max_grad_norm=0.3,
            report_to="none",
        )

        trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=hf_dataset,
            max_seq_length=config.max_seq_length,
            args=training_args,
            formatting_func=formatting_func,
        )

        print(f"  Training stage: {stage_name}...")
        trainer.train()

        trainer.model.save_pretrained(stage_dir)
        tokenizer.save_pretrained(stage_dir)
        print(f"  Saved adapter: {stage_dir}")

        adapters[stage_name] = stage_dir
        prev_adapter = stage_dir

        # Cleanup GPU memory
        del model, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    print(f"\n{'=' * 60}")
    print("MULTI-STAGE SFT COMPLETE")
    for stage, path in adapters.items():
        print(f"  {stage}: {path}")
    print(f"{'=' * 60}")

    return adapters
