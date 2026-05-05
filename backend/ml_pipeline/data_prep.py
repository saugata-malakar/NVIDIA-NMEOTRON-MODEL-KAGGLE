"""
Data preparation, curation, filtering, and synthetic data generation
for the Nemotron reasoning benchmark.
"""
import pandas as pd
import json
import os
import re
from typing import List, Dict, Optional
from pathlib import Path
from backend.core.config import TRAIN_CSV, TEST_CSV, BASE_DIR
from backend.ml_pipeline.utils import format_training_example, PROMPT_TEMPLATES


CURATED_DIR = BASE_DIR / "data_curated"
CURATED_DIR.mkdir(exist_ok=True)


# ── Task Type Classification ──────────────────────────────────────────

TASK_PATTERNS = {
    "bit_manipulation": r"bit manipulation rule transforms 8-bit binary",
    "encryption": r"secret encryption rules are used on text",
    "numeral_conversion": r"numbers are secretly converted into a different numeral",
    "unit_conversion": r"secret unit conversion is applied to measurements",
    "gravity": r"gravitational constant has been secretly changed",
    "equation_transform": r"secret set of transformation rules is applied to equations",
}


def classify_task(prompt: str) -> str:
    """Classify a prompt into one of the known task categories."""
    for task_name, pattern in TASK_PATTERNS.items():
        if re.search(pattern, prompt):
            return task_name
    return "unknown"


def analyze_dataset(csv_path: str = None) -> Dict:
    """
    Analyze the training dataset: classify tasks, compute statistics,
    and identify data distributions.
    """
    if csv_path is None:
        csv_path = str(TRAIN_CSV)

    df = pd.read_csv(csv_path)
    df["task_type"] = df["prompt"].apply(classify_task)
    df["prompt_length"] = df["prompt"].apply(len)
    df["answer_length"] = df["answer"].astype(str).apply(len)

    task_dist = df["task_type"].value_counts().to_dict()
    stats = {
        "total_samples": len(df),
        "task_distribution": task_dist,
        "avg_prompt_length": round(df["prompt_length"].mean(), 1),
        "avg_answer_length": round(df["answer_length"].mean(), 1),
        "unique_tasks": len(task_dist),
    }

    print("=== Dataset Analysis ===")
    for task, count in task_dist.items():
        pct = count / len(df) * 100
        print(f"  {task:25s}: {count:6d} ({pct:.1f}%)")
    print(f"  Total: {len(df)}")

    return stats


# ── Data Filtering & Curation ─────────────────────────────────────────

def filter_by_task(
    df: pd.DataFrame,
    task_types: List[str],
) -> pd.DataFrame:
    """Filter dataset to only include specific task types."""
    df["task_type"] = df["prompt"].apply(classify_task)
    return df[df["task_type"].isin(task_types)].drop(columns=["task_type"])


def filter_by_quality(
    df: pd.DataFrame,
    min_prompt_length: int = 50,
    max_prompt_length: int = 5000,
    min_answer_length: int = 1,
) -> pd.DataFrame:
    """
    Filter rows based on quality heuristics:
    - Prompt length bounds
    - Non-empty answers
    - Remove duplicates
    """
    filtered = df.copy()
    filtered = filtered[filtered["prompt"].str.len() >= min_prompt_length]
    filtered = filtered[filtered["prompt"].str.len() <= max_prompt_length]
    filtered = filtered[filtered["answer"].astype(str).str.len() >= min_answer_length]
    filtered = filtered.drop_duplicates(subset=["prompt"])
    return filtered


def create_balanced_dataset(
    df: pd.DataFrame,
    samples_per_task: int = 1000,
) -> pd.DataFrame:
    """
    Create a balanced dataset with equal representation from each task type.
    Useful for preventing the model from over-fitting on dominant categories.
    """
    df["task_type"] = df["prompt"].apply(classify_task)
    balanced_parts = []
    for task in df["task_type"].unique():
        task_df = df[df["task_type"] == task]
        if len(task_df) > samples_per_task:
            task_df = task_df.sample(n=samples_per_task, random_state=42)
        balanced_parts.append(task_df)

    result = pd.concat(balanced_parts, ignore_index=True).drop(columns=["task_type"])
    return result.sample(frac=1, random_state=42).reset_index(drop=True)


# ── JSONL Formatting ──────────────────────────────────────────────────

def export_to_jsonl(
    df: pd.DataFrame,
    output_path: str,
    prompt_template: str = "reasoning_v1",
) -> str:
    """
    Export DataFrame to JSONL format suitable for SFTTrainer.
    Each line: {"text": "<formatted_prompt><response_with_boxed_answer>"}
    """
    records = []
    for _, row in df.iterrows():
        text = format_training_example(
            raw_prompt=row["prompt"],
            answer=str(row["answer"]),
            template_key=prompt_template,
        )
        records.append({"text": text})

    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Exported {len(records)} samples to {output_path}")
    return output_path


def export_chat_format_jsonl(
    df: pd.DataFrame,
    output_path: str,
) -> str:
    """
    Export in chat-format JSONL for chat-tuned models.
    Each line: {"messages": [{"role": "system", ...}, {"role": "user", ...}, {"role": "assistant", ...}]}
    """
    records = []
    for _, row in df.iterrows():
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a precise reasoning assistant. Think step-by-step "
                    "and place your final answer inside \\boxed{}."
                )
            },
            {
                "role": "user",
                "content": row["prompt"]
            },
            {
                "role": "assistant",
                "content": (
                    f"Let me analyze this step by step.\n\n"
                    f"After careful analysis, the answer is:\n\n"
                    f"\\boxed{{{row['answer']}}}"
                )
            }
        ]
        records.append({"messages": messages})

    with open(output_path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Exported {len(records)} chat-format samples to {output_path}")
    return output_path


# ── Synthetic Data Generation ─────────────────────────────────────────

def generate_reasoning_chains(
    df: pd.DataFrame,
    model_name: str = None,
    max_samples: int = 100,
) -> pd.DataFrame:
    """
    Use the base Nemotron model to generate chain-of-thought reasoning
    traces for training examples. This augments the dataset with detailed
    step-by-step reasoning before the \\boxed{} answer.

    Requires a running vLLM instance or loads one.
    """
    from vllm import LLM, SamplingParams
    from backend.core.config import BASE_MODEL_NAME

    if model_name is None:
        model_name = BASE_MODEL_NAME

    sample_df = df.head(max_samples).copy()

    llm = LLM(
        model=model_name,
        gpu_memory_utilization=0.85,
        max_model_len=8192,
        trust_remote_code=True,
    )

    cot_prompt_template = (
        "You are an expert at solving reasoning puzzles. "
        "Given the following problem, provide detailed step-by-step reasoning "
        "showing your thought process, then give the final answer in \\boxed{{}}.\n\n"
        "Problem:\n{prompt}\n\n"
        "Step-by-step solution:"
    )

    prompts = [cot_prompt_template.format(prompt=row["prompt"]) for _, row in sample_df.iterrows()]

    sampling_params = SamplingParams(
        temperature=0.7,  # Slight randomness for diversity
        top_p=0.95,
        max_tokens=4096,
    )

    outputs = llm.generate(prompts, sampling_params)

    enhanced_rows = []
    for i, (output, (_, row)) in enumerate(zip(outputs, sample_df.iterrows())):
        generated_reasoning = output.outputs[0].text
        # Append the correct boxed answer
        enhanced_text = (
            f"{generated_reasoning.strip()}\n\n"
            f"Therefore, the final answer is: \\boxed{{{row['answer']}}}"
        )
        enhanced_rows.append({
            "id": row["id"],
            "prompt": row["prompt"],
            "answer": str(row["answer"]),
            "reasoning_chain": enhanced_text,
        })

    return pd.DataFrame(enhanced_rows)


def augment_with_variations(
    df: pd.DataFrame,
    num_variations: int = 2,
) -> pd.DataFrame:
    """
    Create prompt variations by slightly rephrasing the system instruction.
    Helps the model generalize across different phrasings.
    """
    variations = [
        "Solve this step by step. Final answer in \\boxed{}.",
        "Work through this carefully. Put the answer in \\boxed{}.",
        "Analyze the pattern and determine the answer. Use \\boxed{} format.",
    ]

    augmented = [df.copy()]
    for i in range(min(num_variations, len(variations))):
        variant = df.copy()
        prefix = variations[i]
        variant["prompt"] = variant["prompt"].apply(lambda p: f"{prefix}\n\n{p}")
        augmented.append(variant)

    result = pd.concat(augmented, ignore_index=True)
    return result.sample(frac=1, random_state=42).reset_index(drop=True)


# ── Full Pipeline ─────────────────────────────────────────────────────

def prepare_training_data(
    balance: bool = True,
    samples_per_task: int = 2000,
    export_format: str = "jsonl",
    prompt_template: str = "reasoning_v1",
) -> str:
    """
    Full data preparation pipeline:
    1. Load raw CSV
    2. Quality filter
    3. Optionally balance across task types
    4. Export to JSONL
    """
    print("=== Data Preparation Pipeline ===")

    df = pd.read_csv(str(TRAIN_CSV))
    print(f"  Raw samples: {len(df)}")

    df = filter_by_quality(df)
    print(f"  After quality filter: {len(df)}")

    if balance:
        df = create_balanced_dataset(df, samples_per_task=samples_per_task)
        print(f"  After balancing: {len(df)}")

    output_path = str(CURATED_DIR / "train_curated.jsonl")

    if export_format == "chat":
        export_chat_format_jsonl(df, output_path)
    else:
        export_to_jsonl(df, output_path, prompt_template)

    print(f"  Output: {output_path}")
    return output_path
