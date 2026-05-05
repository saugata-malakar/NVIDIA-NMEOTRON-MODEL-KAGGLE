"""
Advanced prompt engineering strategies for the Nemotron reasoning benchmark.
Covers chain-of-thought, few-shot, self-consistency, and reasoning toggles.
"""
from typing import List, Optional


# ── Chain-of-Thought Prompts ──────────────────────────────────────────

COT_SYSTEM_PROMPTS = {
    "standard_cot": (
        "You are a precise reasoning assistant. "
        "Think step by step to solve the problem. "
        "Show your complete reasoning process, then place your final answer "
        "inside \\boxed{}."
    ),
    "detailed_cot": (
        "You are an expert problem solver with deep analytical skills. "
        "For each problem:\n"
        "1. Read and understand the problem carefully.\n"
        "2. Identify the underlying pattern or rule.\n"
        "3. Verify your understanding with at least two provided examples.\n"
        "4. Apply the pattern to the target input.\n"
        "5. Double-check your answer.\n"
        "6. Present your final answer inside \\boxed{}."
    ),
    "nemotron_reasoning_on": (
        "You are a reasoning-enabled Nemotron model. "
        "<reasoning>on</reasoning>\n"
        "Engage deep thinking mode. Analyze the problem systematically, "
        "verify with examples, and output your answer in \\boxed{}."
    ),
    "nemotron_reasoning_budget": (
        "You are a Nemotron reasoning model with controlled thinking depth. "
        "<reasoning>on</reasoning>\n"
        "<budget>medium</budget>\n"
        "Think efficiently. Identify the pattern, verify once, then answer in \\boxed{}."
    ),
}


# ── Few-Shot Strategies ───────────────────────────────────────────────

FEW_SHOT_EXAMPLES = {
    "numeral_conversion": [
        {
            "prompt": "In Alice's Wonderland, numbers are secretly converted. Examples: 11 -> XI, 15 -> XV. Write 38 in Wonderland numeral.",
            "response": "I can see these are Roman numerals.\n38 = 30 + 8 = XXX + VIII = XXXVIII\n\n\\boxed{XXXVIII}"
        },
    ],
    "unit_conversion": [
        {
            "prompt": "In Alice's Wonderland, a secret unit conversion is applied. Example: 10.08 m becomes 6.69, 17.83 m becomes 11.83. Convert 25.09 m.",
            "response": "Let me find the conversion factor:\n10.08 → 6.69: ratio = 6.69/10.08 ≈ 0.6637\n17.83 → 11.83: ratio = 11.83/17.83 ≈ 0.6635\nAverage ratio ≈ 0.6636\n25.09 × 0.6636 ≈ 16.65\n\n\\boxed{16.65}"
        },
    ],
    "gravity": [
        {
            "prompt": "In Alice's Wonderland, the gravitational constant has changed. t=1.37s: d=14.92m, t=4.27s: d=144.96m. Find distance for t=4.41s (d=0.5*g*t^2).",
            "response": "Using d = 0.5*g*t²:\nFrom t=1.37, d=14.92: g = 2*14.92/1.37² = 29.84/1.8769 ≈ 15.90\nFrom t=4.27, d=144.96: g = 2*144.96/4.27² = 289.92/18.2329 ≈ 15.90\nSo g ≈ 15.90\nFor t=4.41: d = 0.5 × 15.90 × 4.41² = 7.95 × 19.4481 ≈ 154.62\n\n\\boxed{154.62}"
        },
    ],
}


def build_few_shot_prompt(
    problem: str,
    task_type: str,
    system_prompt_key: str = "detailed_cot",
    num_shots: int = 1,
) -> str:
    """
    Build a few-shot prompt by prepending solved examples of the same task type.
    """
    system = COT_SYSTEM_PROMPTS.get(system_prompt_key, COT_SYSTEM_PROMPTS["standard_cot"])
    examples = FEW_SHOT_EXAMPLES.get(task_type, [])

    prompt_parts = [
        f"<|system|>\n{system}\n<|end|>\n"
    ]

    for ex in examples[:num_shots]:
        prompt_parts.append(
            f"<|user|>\n{ex['prompt']}\n<|end|>\n"
            f"<|assistant|>\n{ex['response']}\n<|end|>\n"
        )

    prompt_parts.append(
        f"<|user|>\n{problem}\n<|end|>\n"
        f"<|assistant|>\n"
    )

    return "".join(prompt_parts)


# ── Self-Consistency (Majority Voting) ────────────────────────────────

def self_consistency_generate(
    llm,
    prompt: str,
    n_samples: int = 5,
    temperature: float = 0.7,
    max_tokens: int = 4096,
) -> str:
    """
    Generate multiple responses at temperature > 0, extract answers,
    and return the most common (majority vote).
    """
    from vllm import SamplingParams
    from backend.ml_pipeline.utils import extract_final_answer

    params = SamplingParams(
        temperature=temperature,
        top_p=0.95,
        max_tokens=max_tokens,
        n=n_samples,
    )

    outputs = llm.generate([prompt], params)
    answers = []
    for gen in outputs[0].outputs:
        ans = extract_final_answer(gen.text)
        if ans:
            answers.append(ans)

    if not answers:
        return ""

    # Majority vote
    from collections import Counter
    counter = Counter(answers)
    return counter.most_common(1)[0][0]


# ── Reasoning Toggle (Nemotron-specific) ──────────────────────────────

def build_reasoning_toggle_prompt(
    problem: str,
    reasoning_on: bool = True,
    budget: str = "high",
) -> str:
    """
    Build a prompt using Nemotron's reasoning toggle mechanism.
    The model can be instructed to enable/disable deep reasoning
    and control the thinking budget.
    """
    toggle = "on" if reasoning_on else "off"
    budget_tag = f"\n<budget>{budget}</budget>" if reasoning_on else ""

    return (
        f"<|system|>\n"
        f"<reasoning>{toggle}</reasoning>{budget_tag}\n"
        f"You are a precise problem solver. "
        f"{'Analyze deeply and show all reasoning steps.' if reasoning_on else 'Answer directly.'} "
        f"Final answer in \\boxed{{}}.\n"
        f"<|end|>\n"
        f"<|user|>\n{problem}\n<|end|>\n"
        f"<|assistant|>\n"
    )


# ── Prompt Strategy Selector ─────────────────────────────────────────

def select_best_strategy(
    task_type: str,
    use_few_shot: bool = True,
    use_reasoning_toggle: bool = True,
) -> dict:
    """
    Select the optimal prompting strategy based on task type.
    """
    strategy = {
        "system_prompt": "detailed_cot",
        "few_shot": use_few_shot and task_type in FEW_SHOT_EXAMPLES,
        "reasoning_toggle": use_reasoning_toggle,
        "self_consistency_n": 1,
    }

    # Task-specific tuning
    if task_type == "bit_manipulation":
        strategy["system_prompt"] = "detailed_cot"
        strategy["self_consistency_n"] = 5  # Hard task, benefit from voting
    elif task_type == "numeral_conversion":
        strategy["system_prompt"] = "standard_cot"  # Simpler task
        strategy["self_consistency_n"] = 1
    elif task_type == "gravity":
        strategy["system_prompt"] = "detailed_cot"
        strategy["self_consistency_n"] = 3
    elif task_type == "equation_transform":
        strategy["system_prompt"] = "detailed_cot"
        strategy["self_consistency_n"] = 5

    return strategy
