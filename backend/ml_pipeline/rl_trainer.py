"""
Reinforcement Learning training pipelines for Nemotron reasoning:
  - DPO (Direct Preference Optimization)
  - RLVR (RL with Verifiable Rewards) — using outcome-based verification
  - PPO (Proximal Policy Optimization) via TRL

Based on Nemotron-Cascade approach: RLHF first, then domain-wise RLVR.
"""
import os
import torch
import pandas as pd
from typing import Optional, List, Dict
from backend.core.config import BASE_MODEL_NAME, ADAPTERS_DIR, TRAIN_CSV
from backend.ml_pipeline.utils import (
    format_prompt, extract_final_answer, answers_match
)


# ── DPO Training ──────────────────────────────────────────────────────

def create_preference_pairs(
    df: pd.DataFrame,
    model_path: str = None,
    num_samples: int = 500,
    num_generations: int = 4,
) -> pd.DataFrame:
    """
    Generate preference pairs for DPO training:
    1. Generate multiple responses per prompt
    2. Score each response (correct/incorrect via ground truth)
    3. Pair correct (chosen) vs incorrect (rejected)
    """
    from vllm import LLM, SamplingParams

    if model_path is None:
        model_path = BASE_MODEL_NAME

    sample_df = df.head(num_samples)

    llm = LLM(
        model=model_path,
        gpu_memory_utilization=0.85,
        max_model_len=8192,
        trust_remote_code=True,
    )

    # Generate multiple completions per prompt with temperature
    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        max_tokens=4096,
        n=num_generations,
    )

    prompts = [format_prompt(row["prompt"]) for _, row in sample_df.iterrows()]
    outputs = llm.generate(prompts, sampling_params)

    pairs = []
    for i, (output, (_, row)) in enumerate(zip(outputs, sample_df.iterrows())):
        truth = str(row["answer"])
        chosen = None
        rejected = None

        for gen in output.outputs:
            extracted = extract_final_answer(gen.text)
            if extracted and answers_match(extracted, truth):
                if chosen is None:
                    chosen = gen.text
            else:
                if rejected is None:
                    rejected = gen.text

            if chosen and rejected:
                break

        if chosen and rejected:
            pairs.append({
                "prompt": format_prompt(row["prompt"]),
                "chosen": chosen,
                "rejected": rejected,
            })

    print(f"[DPO] Created {len(pairs)} preference pairs from {num_samples} samples")
    return pd.DataFrame(pairs)


def train_dpo(
    preference_df: pd.DataFrame,
    adapter_path: Optional[str] = None,
    run_name: str = "dpo_exp_001",
    learning_rate: float = 5e-5,
    num_epochs: int = 1,
    beta: float = 0.1,
) -> str:
    """
    Train with DPO (Direct Preference Optimization).
    Uses chosen/rejected pairs to align the model toward correct reasoning.
    """
    from datasets import Dataset
    from trl import DPOTrainer, DPOConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel, LoraConfig

    output_dir = os.path.join(str(ADAPTERS_DIR), run_name)
    os.makedirs(output_dir, exist_ok=True)

    # Load model (optionally with a pre-existing LoRA)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
        model = model.merge_and_unload()

    # Apply fresh LoRA for DPO
    peft_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )

    dataset = Dataset.from_pandas(preference_df)

    dpo_config = DPOConfig(
        output_dir=output_dir,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=learning_rate,
        num_train_epochs=num_epochs,
        beta=beta,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,  # Use implicit reference
        args=dpo_config,
        train_dataset=dataset,
        tokenizer=tokenizer,
        peft_config=peft_config,
    )

    print(f"[DPO] Starting DPO training: {run_name}")
    trainer.train()
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    return output_dir


# ── RLVR (RL with Verifiable Rewards) ─────────────────────────────────

def compute_reward(
    generated_text: str,
    ground_truth: str,
) -> float:
    """
    Compute a verifiable reward for RLVR training.
    Based on the Nemotron-Cascade approach:
    - +1.0 for correct answer
    -  0.0 for incorrect
    - -0.5 for no answer extracted (penalize gibberish)
    Bonus for proper \\boxed{} formatting.
    """
    extracted = extract_final_answer(generated_text)

    if extracted is None:
        return -0.5

    # Formatting bonus: reward proper \boxed{} usage
    has_boxed = "\\boxed{" in generated_text
    format_bonus = 0.1 if has_boxed else 0.0

    if answers_match(extracted, ground_truth):
        return 1.0 + format_bonus
    else:
        return 0.0 + format_bonus


def train_rlvr(
    run_name: str = "rlvr_exp_001",
    adapter_path: Optional[str] = None,
    num_samples: int = 1000,
    num_epochs: int = 1,
    learning_rate: float = 1e-5,
) -> str:
    """
    RL with Verifiable Rewards (RLVR) training.
    Uses outcome-based verification (correct/incorrect) as the reward signal.

    Based on Nemotron-Cascade: sequential domain-wise RLVR after initial RLHF
    to preserve prior domain performance.
    """
    from trl import PPOConfig, PPOTrainer, AutoModelForCausalLMWithValueHead
    from transformers import AutoTokenizer
    from datasets import Dataset
    from peft import LoraConfig

    output_dir = os.path.join(str(ADAPTERS_DIR), run_name)
    os.makedirs(output_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Load model with value head for PPO
    model = AutoModelForCausalLMWithValueHead.from_pretrained(
        BASE_MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        peft_config=LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        ),
    )

    # Load training data
    df = pd.read_csv(str(TRAIN_CSV)).head(num_samples)
    prompts = [format_prompt(row["prompt"]) for _, row in df.iterrows()]
    answers = [str(row["answer"]) for _, row in df.iterrows()]

    ppo_config = PPOConfig(
        output_dir=output_dir,
        learning_rate=learning_rate,
        batch_size=4,
        mini_batch_size=2,
        gradient_accumulation_steps=4,
        ppo_epochs=num_epochs,
        log_with="none",
    )

    ppo_trainer = PPOTrainer(
        config=ppo_config,
        model=model,
        tokenizer=tokenizer,
    )

    print(f"[RLVR] Starting RLVR training: {run_name}")

    for epoch in range(num_epochs):
        for i in range(0, len(prompts), ppo_config.batch_size):
            batch_prompts = prompts[i:i + ppo_config.batch_size]
            batch_answers = answers[i:i + ppo_config.batch_size]

            # Tokenize
            input_ids = [tokenizer.encode(p, return_tensors="pt").squeeze() for p in batch_prompts]

            # Generate
            response_tensors = ppo_trainer.generate(input_ids, max_new_tokens=2048)

            # Compute rewards
            rewards = []
            for resp_tensor, truth in zip(response_tensors, batch_answers):
                generated = tokenizer.decode(resp_tensor, skip_special_tokens=True)
                reward = compute_reward(generated, truth)
                rewards.append(torch.tensor(reward))

            # PPO step
            stats = ppo_trainer.step(input_ids, response_tensors, rewards)

            if i % 20 == 0:
                avg_reward = sum(r.item() for r in rewards) / len(rewards)
                print(f"  [RLVR] Epoch {epoch}, Batch {i}: avg_reward={avg_reward:.3f}")

    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[RLVR] Saved adapter to {output_dir}")

    return output_dir
