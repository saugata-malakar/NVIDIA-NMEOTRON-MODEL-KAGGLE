"""
Prompt engineering utilities for the Nemotron reasoning challenge.
Handles formatting training data into model prompts and extracting
answers from model outputs using the \\boxed{} convention.
"""
import re
from typing import Optional


# ── Prompt Templates ───────────────────────────────────────────────────

PROMPT_TEMPLATES = {
    "reasoning_v1": (
        "<|system|>\n"
        "You are a precise reasoning assistant. Think step-by-step and "
        "place your final answer inside \\boxed{{}}.\n"
        "<|end|>\n"
        "<|user|>\n"
        "{prompt}\n"
        "<|end|>\n"
        "<|assistant|>\n"
    ),
    "reasoning_v2": (
        "<|system|>\n"
        "You are an expert problem solver. Analyze the problem carefully, "
        "show your reasoning, then give your final answer inside \\boxed{{}}.\n"
        "<|end|>\n"
        "<|user|>\n"
        "{prompt}\n"
        "<|end|>\n"
        "<|assistant|>\n"
    ),
    "cot_detailed": (
        "<|system|>\n"
        "You are a world-class reasoning engine. For every problem:\n"
        "1. Identify the pattern or rule.\n"
        "2. Verify with at least 2 examples.\n"
        "3. Apply to the target input.\n"
        "4. State your final answer inside \\boxed{{}}.\n"
        "<|end|>\n"
        "<|user|>\n"
        "{prompt}\n"
        "<|end|>\n"
        "<|assistant|>\n"
    ),
    "minimal": (
        "{prompt}\n\n"
        "Think step by step. Put your final answer in \\boxed{{}}.\n"
    ),
}


def format_prompt(raw_prompt: str, template_key: str = "reasoning_v1") -> str:
    """Format a raw problem prompt using the specified template."""
    template = PROMPT_TEMPLATES.get(template_key, PROMPT_TEMPLATES["reasoning_v1"])
    return template.format(prompt=raw_prompt)


def format_training_example(
    raw_prompt: str,
    answer: str,
    template_key: str = "reasoning_v1"
) -> str:
    """Format a complete training example (prompt + response with boxed answer)."""
    formatted_prompt = format_prompt(raw_prompt, template_key)
    response = (
        f"Let me work through this step by step.\n\n"
        f"After careful analysis, the answer is:\n\n"
        f"\\boxed{{{answer}}}"
    )
    return formatted_prompt + response


# ── Answer Extraction ──────────────────────────────────────────────────

def extract_boxed_answer(text: str) -> Optional[str]:
    """
    Extract the last \\boxed{...} content from generated text.
    Handles nested braces properly.
    """
    # Find all \boxed{ occurrences and extract the last one
    pattern = r'\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}'
    matches = re.findall(pattern, text)
    if matches:
        return matches[-1].strip()

    # Fallback: try simpler pattern
    simple_pattern = r'\\boxed\{(.+?)\}'
    simple_matches = re.findall(simple_pattern, text, re.DOTALL)
    if simple_matches:
        return simple_matches[-1].strip()

    return None


def extract_answer_fallback(text: str) -> Optional[str]:
    """
    Fallback answer extraction when \\boxed{} is not found.
    Tries multiple heuristic patterns matching the Kaggle metric.
    """
    # Try "The answer is: X" pattern
    ans_patterns = [
        r'[Tt]he\s+(?:final\s+)?answer\s+is[:\s]+(.+?)(?:\.|$)',
        r'[Aa]nswer[:\s]+(.+?)(?:\.|$)',
        r'[Rr]esult[:\s]+(.+?)(?:\.|$)',
    ]
    for pat in ans_patterns:
        m = re.search(pat, text, re.MULTILINE)
        if m:
            return m.group(1).strip()

    # Last resort: find the last number-like value
    numbers = re.findall(r'[\d]+\.?[\d]*', text)
    if numbers:
        return numbers[-1]

    # Try last non-empty line
    lines = [l.strip() for l in text.strip().split('\n') if l.strip()]
    if lines:
        return lines[-1]

    return None


def extract_final_answer(text: str) -> Optional[str]:
    """Primary extraction: boxed first, then fallback heuristics."""
    answer = extract_boxed_answer(text)
    if answer is not None:
        return answer
    return extract_answer_fallback(text)


# ── Answer Comparison ──────────────────────────────────────────────────

def normalize_answer(answer: str) -> str:
    """Normalize whitespace and common formatting."""
    answer = answer.strip()
    # Remove trailing periods
    answer = answer.rstrip('.')
    return answer


def answers_match(prediction: str, ground_truth: str, rel_tol: float = 0.01) -> bool:
    """
    Check if prediction matches ground truth.
    Tries exact string match first, then numerical comparison
    with relative tolerance (matching Kaggle metric behavior).
    """
    pred = normalize_answer(prediction)
    truth = normalize_answer(ground_truth)

    # Exact string match
    if pred == truth:
        return True

    # Case-insensitive string match
    if pred.lower() == truth.lower():
        return True

    # Numerical comparison with relative tolerance
    try:
        pred_num = float(pred)
        truth_num = float(truth)
        if truth_num == 0:
            return abs(pred_num) < rel_tol
        relative_error = abs(pred_num - truth_num) / abs(truth_num)
        return relative_error <= rel_tol
    except (ValueError, TypeError):
        pass

    return False
