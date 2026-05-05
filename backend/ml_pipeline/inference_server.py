"""
Standalone vLLM inference server module.
Provides a reusable inference engine that can:
  - Serve the base Nemotron model with/without LoRA adapters
  - Handle batched inference
  - Support hot-swapping of LoRA adapters
  - Expose a simple predict() interface for the rest of the pipeline
"""
from typing import List, Optional, Dict, Any
from backend.core.config import (
    BASE_MODEL_NAME,
    VLLM_MAX_TOKENS, VLLM_TOP_P, VLLM_TEMPERATURE,
    VLLM_GPU_MEMORY_UTILIZATION, VLLM_MAX_MODEL_LEN,
    VLLM_MAX_NUM_SEQS,
)
from backend.ml_pipeline.utils import format_prompt, extract_final_answer


class NemotronInferenceEngine:
    """
    Singleton inference engine wrapping vLLM for the Nemotron model.
    Supports LoRA adapter hot-loading.
    """

    def __init__(
        self,
        model_name: str = BASE_MODEL_NAME,
        enable_lora: bool = True,
    ):
        from vllm import LLM
        self.model_name = model_name
        self.llm = LLM(
            model=model_name,
            enable_lora=enable_lora,
            max_lora_rank=32,
            max_model_len=VLLM_MAX_MODEL_LEN,
            gpu_memory_utilization=VLLM_GPU_MEMORY_UTILIZATION,
            max_num_seqs=VLLM_MAX_NUM_SEQS,
            trust_remote_code=True,
        )
        self._current_adapter = None

    def predict(
        self,
        prompts: List[str],
        adapter_path: Optional[str] = None,
        template_key: str = "reasoning_v1",
        max_tokens: int = VLLM_MAX_TOKENS,
        temperature: float = VLLM_TEMPERATURE,
        top_p: float = VLLM_TOP_P,
        n: int = 1,
    ) -> List[Dict[str, Any]]:
        """
        Generate predictions for a batch of raw prompts.
        Returns list of dicts with generated_text, extracted_answer, etc.
        """
        from vllm import SamplingParams

        # Format prompts
        formatted = [format_prompt(p, template_key) for p in prompts]

        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            n=n,
            stop=["<|end|>"],
        )

        # Generate with optional LoRA
        if adapter_path:
            from vllm.lora.request import LoRARequest
            lora_request = LoRARequest("active_adapter", 1, adapter_path)
            outputs = self.llm.generate(
                formatted, sampling_params, lora_request=lora_request
            )
        else:
            outputs = self.llm.generate(formatted, sampling_params)

        results = []
        for output in outputs:
            generations = []
            for gen in output.outputs:
                text = gen.text
                extracted = extract_final_answer(text)
                generations.append({
                    "text": text,
                    "extracted_answer": extracted,
                    "finish_reason": gen.finish_reason,
                })

            results.append({
                "prompt": output.prompt,
                "generations": generations,
                "best_answer": generations[0]["extracted_answer"] if generations else None,
            })

        return results

    def predict_single(
        self,
        prompt: str,
        adapter_path: Optional[str] = None,
        template_key: str = "reasoning_v1",
    ) -> Dict[str, Any]:
        """Convenience method for single prompt inference."""
        results = self.predict(
            [prompt],
            adapter_path=adapter_path,
            template_key=template_key,
        )
        return results[0] if results else {}

    def batch_evaluate(
        self,
        prompts: List[str],
        ground_truths: List[str],
        adapter_path: Optional[str] = None,
        template_key: str = "reasoning_v1",
    ) -> Dict[str, Any]:
        """
        Evaluate a batch against ground truth. Returns accuracy and details.
        """
        from backend.ml_pipeline.utils import answers_match

        results = self.predict(
            prompts,
            adapter_path=adapter_path,
            template_key=template_key,
        )

        correct = 0
        details = []
        for result, truth in zip(results, ground_truths):
            answer = result["best_answer"]
            is_correct = answer is not None and answers_match(answer, truth)
            if is_correct:
                correct += 1
            details.append({
                "ground_truth": truth,
                "predicted": answer or "",
                "correct": is_correct,
            })

        accuracy = correct / len(results) if results else 0.0

        return {
            "accuracy": accuracy,
            "correct": correct,
            "total": len(results),
            "details": details,
        }


# Module-level singleton (lazily initialized)
_engine: Optional[NemotronInferenceEngine] = None


def get_engine() -> NemotronInferenceEngine:
    """Get or create the singleton inference engine."""
    global _engine
    if _engine is None:
        _engine = NemotronInferenceEngine()
    return _engine
