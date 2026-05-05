"""
Detailed evaluation metrics matching the official Kaggle NVIDIA Nemotron Metric.
Supports per-task-type breakdown, confusion analysis, and error categorization.
"""
import re
import pandas as pd
from typing import Dict, List, Optional, Tuple
from backend.ml_pipeline.utils import (
    extract_boxed_answer,
    extract_answer_fallback,
    extract_final_answer,
    answers_match,
    normalize_answer,
)
from backend.ml_pipeline.data_prep import classify_task


# ── Kaggle-Compatible Metric ──────────────────────────────────────────

def kaggle_nemotron_metric(
    predictions: List[str],
    ground_truths: List[str],
    rel_tol: float = 0.01,
) -> Dict:
    """
    Replicate the official Kaggle metric:
    1. Extract answer from \\boxed{} (priority)
    2. Fallback to heuristic patterns
    3. Fallback to last numeric value
    4. Compare: exact string OR numeric within rel_tol
    """
    correct = 0
    results = []

    for pred_text, truth in zip(predictions, ground_truths):
        extracted = extract_final_answer(pred_text)
        is_correct = False

        if extracted is not None:
            is_correct = answers_match(extracted, truth, rel_tol)

        if is_correct:
            correct += 1

        # Categorize extraction method
        method = "none"
        if extracted:
            if "\\boxed{" in pred_text:
                method = "boxed"
            else:
                method = "fallback"

        results.append({
            "ground_truth": truth,
            "extracted": extracted or "",
            "correct": is_correct,
            "extraction_method": method,
        })

    total = len(predictions)
    accuracy = correct / total if total > 0 else 0.0

    return {
        "accuracy": accuracy,
        "correct": correct,
        "total": total,
        "results": results,
    }


# ── Per-Task Breakdown ────────────────────────────────────────────────

def evaluate_per_task(
    df: pd.DataFrame,
    predictions: List[str],
) -> Dict[str, Dict]:
    """
    Break down accuracy by task type (bit manipulation, encryption, etc.)
    """
    df = df.copy()
    df["task_type"] = df["prompt"].apply(classify_task)
    df["prediction"] = predictions
    df["ground_truth"] = df["answer"].astype(str)

    task_results = {}
    for task_type in df["task_type"].unique():
        task_df = df[df["task_type"] == task_type]
        preds = task_df["prediction"].tolist()
        truths = task_df["ground_truth"].tolist()

        metric = kaggle_nemotron_metric(preds, truths)
        task_results[task_type] = {
            "accuracy": metric["accuracy"],
            "correct": metric["correct"],
            "total": metric["total"],
        }

    return task_results


# ── Error Analysis ────────────────────────────────────────────────────

def categorize_errors(
    predictions: List[str],
    ground_truths: List[str],
    prompts: List[str],
) -> Dict[str, List]:
    """
    Categorize errors into buckets:
    - no_answer: Model produced no extractable answer
    - wrong_format: Answer found but not in \\boxed{}
    - numeric_close: Numerically close but outside tolerance
    - completely_wrong: Extracted answer is totally different
    """
    categories = {
        "no_answer": [],
        "wrong_format": [],
        "numeric_close": [],
        "completely_wrong": [],
    }

    for i, (pred, truth) in enumerate(zip(predictions, ground_truths)):
        extracted = extract_final_answer(pred)

        if extracted is None:
            categories["no_answer"].append(i)
            continue

        if answers_match(extracted, truth):
            continue  # Correct, skip

        # Check if it was extracted via fallback (no \boxed{})
        boxed = extract_boxed_answer(pred)
        if boxed is None and extracted is not None:
            categories["wrong_format"].append(i)

        # Check if numerically close
        try:
            pred_num = float(normalize_answer(extracted))
            truth_num = float(normalize_answer(truth))
            rel_err = abs(pred_num - truth_num) / abs(truth_num) if truth_num != 0 else abs(pred_num)
            if rel_err < 0.05:  # Within 5% but outside competition 1% tolerance
                categories["numeric_close"].append(i)
                continue
        except (ValueError, TypeError):
            pass

        categories["completely_wrong"].append(i)

    summary = {k: len(v) for k, v in categories.items()}
    print("=== Error Analysis ===")
    for cat, count in summary.items():
        print(f"  {cat:20s}: {count}")

    return categories


# ── Full Evaluation Report ────────────────────────────────────────────

def generate_eval_report(
    df: pd.DataFrame,
    predictions: List[str],
) -> Dict:
    """
    Generate a comprehensive evaluation report:
    - Overall accuracy
    - Per-task accuracy
    - Error analysis
    - Extraction method distribution
    """
    ground_truths = df["answer"].astype(str).tolist()

    overall = kaggle_nemotron_metric(predictions, ground_truths)
    per_task = evaluate_per_task(df, predictions)
    errors = categorize_errors(predictions, ground_truths, df["prompt"].tolist())

    # Extraction method distribution
    methods = [r["extraction_method"] for r in overall["results"]]
    method_dist = {}
    for m in set(methods):
        method_dist[m] = methods.count(m)

    report = {
        "overall_accuracy": overall["accuracy"],
        "correct": overall["correct"],
        "total": overall["total"],
        "per_task_accuracy": per_task,
        "error_categories": {k: len(v) for k, v in errors.items()},
        "extraction_methods": method_dist,
    }

    print("\n=== Evaluation Report ===")
    print(f"  Overall Accuracy: {report['overall_accuracy']:.4f} "
          f"({report['correct']}/{report['total']})")
    print("\n  Per-Task Breakdown:")
    for task, stats in per_task.items():
        print(f"    {task:25s}: {stats['accuracy']:.4f} ({stats['correct']}/{stats['total']})")
    print(f"\n  Extraction Methods: {method_dist}")

    return report
