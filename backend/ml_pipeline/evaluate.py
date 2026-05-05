"""
Evaluation script using vLLM for fast inference and custom metrics.
"""
import pandas as pd
from typing import List, Tuple
from vllm import LLM, SamplingParams
from backend.core.config import (
    BASE_MODEL_NAME,
    VLLM_MAX_TOKENS,
    VLLM_TOP_P,
    VLLM_TEMPERATURE,
    VLLM_MAX_NUM_SEQS,
    VLLM_GPU_MEMORY_UTILIZATION,
    VLLM_MAX_MODEL_LEN
)
from backend.ml_pipeline.utils import (
    format_prompt,
    extract_final_answer,
    answers_match
)


def run_evaluation(
    adapter_path: str,
    test_df: pd.DataFrame,
    prompt_template: str = "reasoning_v1"
) -> Tuple[float, int, int]:
    """
    Run evaluation using vLLM with the specified LoRA adapter.
    """
    print(f"Loading vLLM with base model {BASE_MODEL_NAME} and adapter {adapter_path}")
    
    # Initialize vLLM with LoRA
    # Requires vllm >= 0.3.0 for LoRA support
    llm = LLM(
        model=BASE_MODEL_NAME,
        enable_lora=True,
        max_lora_rank=32,
        max_model_len=VLLM_MAX_MODEL_LEN,
        gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION,
        max_num_seqs=VLLM_MAX_NUM_SEQS,
        trust_remote_code=True
    )

    sampling_params = SamplingParams(
        temperature=VLLM_TEMPERATURE,
        top_p=VLLM_TOP_P,
        max_tokens=VLLM_MAX_TOKENS,
        stop=["<|end|>"]
    )

    prompts = []
    ground_truths = []
    for _, row in test_df.iterrows():
        formatted_prompt = format_prompt(row["prompt"], prompt_template)
        prompts.append(formatted_prompt)
        ground_truths.append(str(row.get("answer", "")))

    print(f"Running inference on {len(prompts)} samples...")
    # Generate using LoRA adapter
    # Note: Using lora_request in vLLM API
    from vllm.lora.request import LoRARequest
    lora_request = LoRARequest("adapter_1", 1, adapter_path)

    outputs = llm.generate(
        prompts,
        sampling_params=sampling_params,
        lora_request=lora_request
    )

    correct_count = 0
    total_count = len(outputs)

    print("Scoring outputs...")
    for output, truth in zip(outputs, ground_truths):
        generated_text = output.outputs[0].text
        extracted_ans = extract_final_answer(generated_text)
        
        if extracted_ans and answers_match(extracted_ans, truth):
            correct_count += 1

    accuracy = correct_count / total_count if total_count > 0 else 0.0
    print(f"Evaluation complete. Accuracy: {accuracy:.4f} ({correct_count}/{total_count})")
    
    return accuracy, correct_count, total_count
