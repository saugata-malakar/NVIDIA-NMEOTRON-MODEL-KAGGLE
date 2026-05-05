"""
Error pattern analyzer for the reasoning benchmark.
Identifies systematic weaknesses in model performance
and suggests targeted improvements.
"""
import re
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import Counter
from backend.ml_pipeline.data_prep import classify_task
from backend.ml_pipeline.utils import (
    extract_boxed_answer, extract_final_answer,
    answers_match, normalize_answer,
)


class ErrorAnalyzer:
    """
    Comprehensive error analysis for model predictions on the reasoning benchmark.
    Identifies:
      - Multi-hop reasoning failures
      - Long-context degradation
      - Numerical extraction issues
      - Task-specific weaknesses
      - Format compliance gaps
    """

    def __init__(self):
        self.error_categories = {
            "no_boxed": [],      # Generated but no \boxed{}
            "no_answer": [],     # Could not extract any answer
            "wrong_answer": [],  # Extracted but incorrect
            "close_numeric": [], # Numerically close but outside tolerance
            "format_error": [],  # Garbled/malformed output
            "truncated": [],     # Response was cut off (hit token limit)
        }
        self.task_errors: Dict[str, List] = {}

    def analyze(
        self,
        prompts: List[str],
        predictions: List[str],
        ground_truths: List[str],
    ) -> Dict:
        """
        Run full error analysis on predictions.
        Returns comprehensive report.
        """
        self.error_categories = {k: [] for k in self.error_categories}
        self.task_errors = {}
        correct_count = 0

        for i, (prompt, pred, truth) in enumerate(
            zip(prompts, predictions, ground_truths)
        ):
            task_type = classify_task(prompt)
            extracted = extract_final_answer(pred)
            boxed = extract_boxed_answer(pred)

            if task_type not in self.task_errors:
                self.task_errors[task_type] = {"correct": 0, "wrong": 0, "errors": []}

            is_correct = extracted is not None and answers_match(extracted, truth)

            if is_correct:
                correct_count += 1
                self.task_errors[task_type]["correct"] += 1
                continue

            # Categorize the error
            self.task_errors[task_type]["wrong"] += 1
            error_info = {
                "index": i,
                "task_type": task_type,
                "ground_truth": truth,
                "extracted": extracted,
                "prompt_length": len(prompt),
                "response_length": len(pred),
            }

            if len(pred.strip()) < 10:
                self.error_categories["format_error"].append(error_info)
            elif pred.endswith("...") or len(pred) > 7600:
                self.error_categories["truncated"].append(error_info)
            elif extracted is None and boxed is None:
                self.error_categories["no_boxed"].append(error_info)
            elif extracted is None:
                self.error_categories["no_answer"].append(error_info)
            else:
                # Check if numerically close
                try:
                    pred_num = float(normalize_answer(extracted))
                    truth_num = float(normalize_answer(truth))
                    rel_err = abs(pred_num - truth_num) / abs(truth_num) if truth_num != 0 else abs(pred_num)
                    if rel_err < 0.05:
                        error_info["relative_error"] = rel_err
                        self.error_categories["close_numeric"].append(error_info)
                        continue
                except (ValueError, TypeError):
                    pass
                self.error_categories["wrong_answer"].append(error_info)

            self.task_errors[task_type]["errors"].append(error_info)

        return self._build_report(len(prompts), correct_count)

    def _build_report(self, total: int, correct: int) -> Dict:
        """Build the analysis report."""
        report = {
            "overview": {
                "total": total,
                "correct": correct,
                "accuracy": correct / total if total > 0 else 0,
                "errors": total - correct,
            },
            "error_breakdown": {
                cat: len(errors) for cat, errors in self.error_categories.items()
            },
            "task_breakdown": {},
            "recommendations": [],
        }

        # Task-level breakdown
        for task, data in self.task_errors.items():
            total_task = data["correct"] + data["wrong"]
            report["task_breakdown"][task] = {
                "correct": data["correct"],
                "wrong": data["wrong"],
                "total": total_task,
                "accuracy": data["correct"] / total_task if total_task > 0 else 0,
            }

        # Generate recommendations
        report["recommendations"] = self._generate_recommendations(report)

        return report

    def _generate_recommendations(self, report: Dict) -> List[str]:
        """Generate actionable recommendations based on error patterns."""
        recs = []

        errors = report["error_breakdown"]

        # Format issues
        no_boxed = errors.get("no_boxed", 0)
        if no_boxed > report["overview"]["total"] * 0.1:
            recs.append(
                f"HIGH PRIORITY: {no_boxed} responses ({100*no_boxed/report['overview']['total']:.0f}%) "
                f"lack \\boxed{{}} formatting. Run more format-following SFT (Stage 1.1) "
                f"or increase format_reward_weight in RLVR."
            )

        # Truncation
        truncated = errors.get("truncated", 0)
        if truncated > 5:
            recs.append(
                f"TRUNCATION: {truncated} responses hit the token limit. "
                f"Use RLVR length budget control or shorter reasoning prompts."
            )

        # Close numerics
        close = errors.get("close_numeric", 0)
        if close > 10:
            recs.append(
                f"PRECISION: {close} answers are numerically close but outside tolerance. "
                f"Fine-tune on more numerical precision examples. "
                f"Check rounding — competition uses rel_tol=0.01."
            )

        # Task-specific weaknesses
        for task, stats in report["task_breakdown"].items():
            if stats["accuracy"] < 0.3 and stats["total"] > 10:
                recs.append(
                    f"WEAK TASK: '{task}' accuracy is {stats['accuracy']:.1%}. "
                    f"Add more {task} examples to training data or use task-specific few-shot prompts."
                )

        # Multi-hop reasoning
        wrong_answers = errors.get("wrong_answer", 0)
        if wrong_answers > report["overview"]["total"] * 0.3:
            recs.append(
                f"REASONING: {wrong_answers} completely wrong answers suggest "
                f"multi-hop reasoning failures. Consider DPO training with "
                f"correct/incorrect preference pairs."
            )

        if not recs:
            recs.append("Model performing well across all categories. Consider ensemble strategies.")

        return recs

    def print_report(self, report: Dict):
        """Pretty-print the error analysis report."""
        print("\n" + "=" * 70)
        print("ERROR ANALYSIS REPORT")
        print("=" * 70)

        ov = report["overview"]
        print(f"\n  Overall: {ov['accuracy']:.1%} ({ov['correct']}/{ov['total']})")
        print(f"  Errors: {ov['errors']}")

        print("\n  Error Categories:")
        for cat, count in report["error_breakdown"].items():
            if count > 0:
                pct = 100 * count / ov["total"]
                bar = "█" * int(pct / 2)
                print(f"    {cat:20s}: {count:4d} ({pct:5.1f}%) {bar}")

        print("\n  Per-Task Accuracy:")
        for task, stats in sorted(
            report["task_breakdown"].items(),
            key=lambda x: x[1]["accuracy"]
        ):
            bar = "█" * int(stats["accuracy"] * 20)
            print(f"    {task:25s}: {stats['accuracy']:.1%} ({stats['correct']}/{stats['total']}) {bar}")

        print("\n  Recommendations:")
        for i, rec in enumerate(report["recommendations"], 1):
            print(f"    {i}. {rec}")

        print("=" * 70)
