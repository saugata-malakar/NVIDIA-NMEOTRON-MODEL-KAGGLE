"""
Baseline testing: load the base Nemotron model (no LoRA) and evaluate
on the training set to establish a zero-shot accuracy benchmark.
"""
import pandas as pd
from typing import Dict, List, Tuple
from backend.core.config import (
    BASE_MODEL_NAME, TRAIN_CSV, TEST_CSV,
    VLLM_MAX_TOKENS, VLLM_TEMPERATURE, VLLM_TOP_P,
    VLLM_GPU_MEMORY_UTILIZATION, VLLM_MAX_MODEL_LEN
)
from backend.ml_pipeline.utils import (
    format_prompt, extract_final_answer, answers_match
)


def run_baseline_test(
    dataset_path: str = None,
    max_samples: int = 100,
    prompt_template: str = "reasoning_v1"
) -> Dict:
    """
    Run zero-shot baseline evaluation on the base model (no LoRA).
    Returns accuracy metrics and per-sample results.
    """
    from vllm import LLM, SamplingParams

    if dataset_path is None:
        dataset_path = str(TRAIN_CSV)

    df = pd.read_csv(dataset_path)
    if max_samples:
        df = df.head(max_samples)

    print(f"[Baseline] Loading base model: {BASE_MODEL_NAME}")
    llm = LLM(
        model=BASE_MODEL_NAME,
        gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION,
        max_model_len=VLLM_MAX_MODEL_LEN,
        trust_remote_code=True,
    )

    sampling_params = SamplingParams(
        temperature=VLLM_TEMPERATURE,
        top_p=VLLM_TOP_P,
        max_tokens=VLLM_MAX_TOKENS,
        stop=["<|end|>"],
    )

    # Format prompts
    prompts = [format_prompt(row["prompt"], prompt_template) for _, row in df.iterrows()]
    ground_truths = [str(row["answer"]) for _, row in df.iterrows()]

    print(f"[Baseline] Generating responses for {len(prompts)} samples...")
    outputs = llm.generate(prompts, sampling_params)

    # Score
    results = []
    correct = 0
    for i, (output, truth) in enumerate(zip(outputs, ground_truths)):
        generated = output.outputs[0].text
        extracted = extract_final_answer(generated)
        is_correct = extracted is not None and answers_match(extracted, truth)
        if is_correct:
            correct += 1
        results.append({
            "id": str(df.iloc[i]["id"]),
            "ground_truth": truth,
            "extracted_answer": extracted or "",
            "is_correct": is_correct,
            "generated_text_preview": generated[:200],
        })

    accuracy = correct / len(results) if results else 0.0

    print(f"[Baseline] Zero-shot accuracy: {accuracy:.4f} ({correct}/{len(results)})")

    return {
        "model": BASE_MODEL_NAME,
        "prompt_template": prompt_template,
        "total_samples": len(results),
        "correct": correct,
        "accuracy": accuracy,
        "results": results,
    }


def compare_prompt_templates(
    max_samples: int = 50
) -> List[Dict]:
    """
    Compare different prompt templates to find the best zero-shot strategy.
    """
    templates = ["reasoning_v1", "reasoning_v2", "cot_detailed", "minimal"]
    comparison = []

    for template in templates:
        print(f"\n--- Testing template: {template} ---")
        result = run_baseline_test(
            max_samples=max_samples,
            prompt_template=template
        )
        comparison.append({
            "template": template,
            "accuracy": result["accuracy"],
            "correct": result["correct"],
            "total": result["total_samples"],
        })

    # Sort by accuracy
    comparison.sort(key=lambda x: x["accuracy"], reverse=True)
    print("\n=== Prompt Template Comparison ===")
    for entry in comparison:
        print(f"  {entry['template']:20s} → {entry['accuracy']:.4f} ({entry['correct']}/{entry['total']})")

    return comparison
