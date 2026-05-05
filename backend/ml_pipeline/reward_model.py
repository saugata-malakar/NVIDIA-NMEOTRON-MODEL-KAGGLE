"""
Reward model module for RLHF/RLVR training.

Implements:
  1. Verifiable reward (accuracy-based, for RLVR)
  2. Format reward (\\boxed{} compliance)
  3. Length-penalized reward (budget control from Nemotron-Cascade)
  4. GenRM proxy (generalized reward model via NeMo)
"""
import re
import math
from typing import Optional, Dict
from backend.ml_pipeline.utils import (
    extract_boxed_answer,
    extract_final_answer,
    answers_match,
)


class RewardModel:
    """
    Multi-signal reward model combining:
      - Accuracy verification
      - Format compliance (\\boxed{})
      - Length budget control
      - Optional external reward model (GenRM)
    """

    def __init__(
        self,
        accuracy_weight: float = 3.0,
        format_weight: float = 2.0,
        length_penalty_threshold: int = 4000,
        length_penalty_scale: float = 0.001,
        use_genrm: bool = False,
        genrm_model: Optional[str] = None,
    ):
        self.accuracy_weight = accuracy_weight
        self.format_weight = format_weight
        self.length_penalty_threshold = length_penalty_threshold
        self.length_penalty_scale = length_penalty_scale
        self.use_genrm = use_genrm
        self.genrm_model = genrm_model
        self._genrm_pipeline = None

    def compute_reward(
        self,
        generated_text: str,
        ground_truth: str,
        prompt: Optional[str] = None,
    ) -> Dict[str, float]:
        """
        Compute composite reward for a single generation.
        Returns individual signal scores and total reward.
        """
        signals = {}

        # Signal 1: Accuracy (verifiable)
        extracted = extract_final_answer(generated_text)
        if extracted is None:
            signals["accuracy"] = -1.0
        elif answers_match(extracted, ground_truth):
            signals["accuracy"] = 1.0
        else:
            signals["accuracy"] = -0.5

        # Signal 2: Format compliance
        has_boxed = extract_boxed_answer(generated_text) is not None
        signals["format"] = 1.0 if has_boxed else -0.3

        # Signal 3: Length budget (from Nemotron-Cascade)
        text_length = len(generated_text)
        if text_length > self.length_penalty_threshold:
            excess = text_length - self.length_penalty_threshold
            # Quadratic penalty beyond threshold
            signals["length_penalty"] = -self.length_penalty_scale * (excess ** 2) / 1e6
        else:
            signals["length_penalty"] = 0.0

        # Signal 4: Reasoning quality heuristics
        signals["reasoning_quality"] = self._assess_reasoning_quality(generated_text)

        # Signal 5: Optional GenRM score
        if self.use_genrm and prompt:
            signals["genrm"] = self._compute_genrm_score(prompt, generated_text)

        # Composite reward
        total = (
            self.accuracy_weight * signals["accuracy"]
            + self.format_weight * signals["format"]
            + signals["length_penalty"]
            + 0.5 * signals["reasoning_quality"]
            + (1.0 * signals.get("genrm", 0.0) if self.use_genrm else 0.0)
        )

        signals["total"] = total
        return signals

    def _assess_reasoning_quality(self, text: str) -> float:
        """
        Heuristic assessment of reasoning quality.
        Rewards structured, step-by-step reasoning.
        """
        score = 0.0

        # Check for step-by-step markers
        step_markers = [
            r'step\s*\d', r'first', r'then', r'therefore',
            r'next', r'finally', r'so\s+the', r'let\s+me',
        ]
        step_count = sum(
            1 for pattern in step_markers
            if re.search(pattern, text, re.IGNORECASE)
        )
        score += min(step_count * 0.1, 0.5)

        # Check for mathematical reasoning
        math_markers = [r'\d+\s*[\+\-\*\/\=]\s*\d+', r'ratio', r'factor', r'formula']
        math_count = sum(
            1 for pattern in math_markers
            if re.search(pattern, text, re.IGNORECASE)
        )
        score += min(math_count * 0.1, 0.3)

        # Penalize very short responses (likely no reasoning)
        if len(text) < 50:
            score -= 0.5

        # Penalize repetition
        lines = text.split('\n')
        if len(lines) > 5:
            unique_lines = set(l.strip() for l in lines if l.strip())
            repetition_ratio = 1.0 - (len(unique_lines) / len(lines))
            if repetition_ratio > 0.3:
                score -= 0.5

        return max(-1.0, min(1.0, score))

    def _compute_genrm_score(self, prompt: str, response: str) -> float:
        """
        Compute score from an external generalized reward model.
        Falls back to heuristic if model unavailable.
        """
        try:
            if self._genrm_pipeline is None:
                from transformers import pipeline
                self._genrm_pipeline = pipeline(
                    "text-classification",
                    model=self.genrm_model,
                    device_map="auto",
                )

            input_text = f"Prompt: {prompt[:500]}\nResponse: {response[:1000]}"
            result = self._genrm_pipeline(input_text)
            # Normalize score to [-1, 1]
            score = result[0]["score"] * 2 - 1
            return score

        except Exception:
            # Fallback to heuristic
            return self._assess_reasoning_quality(response)

    def batch_compute(
        self,
        generations: list,
        ground_truths: list,
        prompts: Optional[list] = None,
    ) -> list:
        """Compute rewards for a batch of generations."""
        results = []
        for i, (gen, truth) in enumerate(zip(generations, ground_truths)):
            prompt = prompts[i] if prompts else None
            reward = self.compute_reward(gen, truth, prompt)
            results.append(reward)
        return results


# ── RLVR Environment Configs ─────────────────────────────────────────

class ShortReasoningEnv:
    """
    Short reasoning environment (Nemotron-Cascade style).
    Direct answers with minimal reasoning (<512 tokens).
    """
    max_tokens = 512
    system_prompt = (
        "Answer directly and concisely. "
        "Put your final answer in \\boxed{}."
    )


class LongReasoningEnv:
    """
    Long reasoning environment.
    Full chain-of-thought reasoning (up to 7680 tokens).
    """
    max_tokens = 7680
    system_prompt = (
        "Think step by step. Show your complete reasoning process. "
        "Then place your final answer inside \\boxed{}."
    )


def select_environment(prompt: str) -> type:
    """
    Select the appropriate reasoning environment based on task complexity.
    Simple tasks → ShortReasoningEnv
    Complex tasks → LongReasoningEnv
    """
    from backend.ml_pipeline.data_prep import classify_task
    task_type = classify_task(prompt)

    # Simple tasks: numeral conversion, unit conversion
    simple_tasks = ["numeral_conversion"]
    if task_type in simple_tasks:
        return ShortReasoningEnv

    return LongReasoningEnv
