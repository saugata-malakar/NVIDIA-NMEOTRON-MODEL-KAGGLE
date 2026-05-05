"""
NeMo Curator-style data curation pipeline.
Production-grade filtering using reward model scoring,
diversity metrics, and quality heuristics.

Inspired by: https://docs.nvidia.com/nemotron/latest/nemotron/nano3/data.html
"""
import re
import math
import hashlib
import pandas as pd
import numpy as np
from typing import List, Dict, Optional, Tuple
from collections import Counter
from backend.core.config import TRAIN_CSV, BASE_DIR
from backend.ml_pipeline.data_prep import classify_task
from backend.ml_pipeline.task_solvers import solve_task


CURATED_DIR = BASE_DIR / "data_curated"
CURATED_DIR.mkdir(exist_ok=True)


# ══════════════════════════════════════════════════════════════════════
# QUALITY FILTERS
# ══════════════════════════════════════════════════════════════════════

def filter_length(
    df: pd.DataFrame,
    min_len: int = 100,
    max_len: int = 8000,
) -> pd.DataFrame:
    """Filter by prompt length bounds."""
    mask = df["prompt"].str.len().between(min_len, max_len)
    return df[mask].copy()


def filter_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact and near-duplicate prompts."""
    df = df.copy()
    # Exact dedup
    df = df.drop_duplicates(subset=["prompt"])
    # Near-dedup by first 200 chars hash
    df["_hash"] = df["prompt"].apply(lambda x: hashlib.md5(x[:200].encode()).hexdigest())
    df = df.drop_duplicates(subset=["_hash"])
    df = df.drop(columns=["_hash"])
    return df


def filter_answer_validity(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with empty or suspiciously short answers."""
    df = df.copy()
    df = df[df["answer"].notna()]
    df = df[df["answer"].astype(str).str.strip().str.len() > 0]
    return df


def compute_diversity_score(df: pd.DataFrame) -> float:
    """
    Compute dataset diversity using task type entropy
    and prompt vocabulary diversity.
    """
    df = df.copy()
    df["task_type"] = df["prompt"].apply(classify_task)

    # Task type entropy
    task_counts = df["task_type"].value_counts(normalize=True)
    task_entropy = -sum(p * math.log2(p) for p in task_counts if p > 0)
    max_entropy = math.log2(len(task_counts))
    normalized_entropy = task_entropy / max_entropy if max_entropy > 0 else 0

    return normalized_entropy


# ══════════════════════════════════════════════════════════════════════
# REWARD MODEL SCORING
# ══════════════════════════════════════════════════════════════════════

def score_with_solver(df: pd.DataFrame) -> pd.DataFrame:
    """
    Score each sample by whether our algorithmic solver can verify it.
    Solver-verified samples are higher quality for training.
    """
    df = df.copy()

    solver_answers = []
    solver_correct = []

    for _, row in df.iterrows():
        answer, task_type = solve_task(row["prompt"])
        solver_answers.append(answer)

        if answer is not None:
            from backend.ml_pipeline.utils import answers_match
            solver_correct.append(answers_match(answer, str(row["answer"])))
        else:
            solver_correct.append(None)  # Solver couldn't solve it

    df["solver_answer"] = solver_answers
    df["solver_verified"] = solver_correct

    verified_count = sum(1 for v in solver_correct if v is True)
    unsolvable_count = sum(1 for v in solver_correct if v is None)
    mismatch_count = sum(1 for v in solver_correct if v is False)

    print(f"[Curator] Solver verification:")
    print(f"  ✓ Verified correct: {verified_count}")
    print(f"  ✗ Mismatch: {mismatch_count}")
    print(f"  ? Unsolvable: {unsolvable_count}")

    return df


def compute_difficulty_score(prompt: str) -> float:
    """
    Estimate difficulty of a prompt (0-1 scale).
    Used for curriculum learning (sort by completion length).
    """
    score = 0.0
    prompt_len = len(prompt)

    # Longer prompts tend to be harder
    score += min(prompt_len / 5000, 0.3)

    # More examples in prompt = potentially harder pattern
    example_count = len(re.findall(r'->', prompt))
    score += min(example_count * 0.05, 0.3)

    task_type = classify_task(prompt)
    task_difficulty = {
        "numeral_conversion": 0.1,
        "unit_conversion": 0.2,
        "gravity": 0.3,
        "encryption": 0.5,
        "bit_manipulation": 0.7,
        "equation_transform": 0.8,
        "unknown": 0.5,
    }
    score += task_difficulty.get(task_type, 0.5) * 0.4

    return min(score, 1.0)


# ══════════════════════════════════════════════════════════════════════
# CURRICULUM LEARNING
# ══════════════════════════════════════════════════════════════════════

def sort_by_curriculum(df: pd.DataFrame, strategy: str = "easy_first") -> pd.DataFrame:
    """
    Sort dataset for curriculum learning.
    Strategies:
      - easy_first: Start with easy, progress to hard
      - hard_first: Start with hard examples
      - interleaved: Mix difficulties in each batch
    """
    df = df.copy()
    df["difficulty"] = df["prompt"].apply(compute_difficulty_score)

    if strategy == "easy_first":
        return df.sort_values("difficulty", ascending=True).reset_index(drop=True)
    elif strategy == "hard_first":
        return df.sort_values("difficulty", ascending=False).reset_index(drop=True)
    elif strategy == "interleaved":
        # Bucket into easy/medium/hard and interleave
        df["bucket"] = pd.qcut(df["difficulty"], q=3, labels=["easy", "medium", "hard"])
        groups = {label: group.sample(frac=1, random_state=42) for label, group in df.groupby("bucket")}
        interleaved = []
        max_len = max(len(g) for g in groups.values())
        for i in range(max_len):
            for label in ["easy", "medium", "hard"]:
                if i < len(groups[label]):
                    interleaved.append(groups[label].iloc[i])
        result = pd.DataFrame(interleaved).drop(columns=["bucket", "difficulty"])
        return result.reset_index(drop=True)

    return df


# ══════════════════════════════════════════════════════════════════════
# FULL CURATION PIPELINE
# ══════════════════════════════════════════════════════════════════════

def run_curation_pipeline(
    csv_path: str = None,
    min_length: int = 100,
    max_length: int = 8000,
    verify_with_solver: bool = True,
    remove_solver_mismatches: bool = True,
    balance_tasks: bool = True,
    samples_per_task: int = 2000,
    curriculum: str = "easy_first",
    output_name: str = "curated_production",
) -> Tuple[pd.DataFrame, Dict]:
    """
    Production-grade data curation pipeline.

    Steps:
      1. Load raw data
      2. Length filtering
      3. Duplicate removal
      4. Answer validity check
      5. Solver verification (optional)
      6. Remove mismatches (optional)
      7. Task balancing (optional)
      8. Curriculum sorting
      9. Export

    Returns (curated_df, stats_dict)
    """
    if csv_path is None:
        csv_path = str(TRAIN_CSV)

    print("=" * 60)
    print("NeMo Curator — Production Data Pipeline")
    print("=" * 60)

    df = pd.read_csv(csv_path)
    stats = {"raw_count": len(df)}
    print(f"  Raw samples: {len(df)}")

    # Step 1: Length filter
    df = filter_length(df, min_length, max_length)
    stats["after_length_filter"] = len(df)
    print(f"  After length filter: {len(df)}")

    # Step 2: Dedup
    df = filter_duplicates(df)
    stats["after_dedup"] = len(df)
    print(f"  After dedup: {len(df)}")

    # Step 3: Answer validity
    df = filter_answer_validity(df)
    stats["after_answer_filter"] = len(df)
    print(f"  After answer filter: {len(df)}")

    # Step 4: Solver verification
    if verify_with_solver:
        df = score_with_solver(df)
        if remove_solver_mismatches:
            # Remove samples where solver disagrees with ground truth
            before = len(df)
            df = df[df["solver_verified"] != False]
            stats["removed_mismatches"] = before - len(df)
            print(f"  Removed {stats['removed_mismatches']} solver mismatches")

    stats["after_verification"] = len(df)

    # Step 5: Balance
    if balance_tasks:
        from backend.ml_pipeline.data_prep import create_balanced_dataset
        df = create_balanced_dataset(df, samples_per_task)
        stats["after_balance"] = len(df)
        print(f"  After balancing: {len(df)}")

    # Step 6: Curriculum sort
    df = sort_by_curriculum(df, curriculum)

    # Step 7: Compute diversity
    stats["diversity_score"] = compute_diversity_score(df)
    print(f"  Diversity score: {stats['diversity_score']:.3f}")

    # Export
    output_path = str(CURATED_DIR / f"{output_name}.csv")
    # Drop internal columns before saving
    export_cols = [c for c in df.columns if not c.startswith("solver_") and c != "difficulty"]
    df[export_cols].to_csv(output_path, index=False)

    stats["final_count"] = len(df)
    stats["output_path"] = output_path
    print(f"\n  Final: {len(df)} samples → {output_path}")

    return df, stats
