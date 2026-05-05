"""
LoRA Fine-tuning script for Nemotron-3-Nano-30B.
Uses PEFT, TRL SFTTrainer, and Hugging Face Transformers.
"""
import os
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer
from backend.core.config import (
    BASE_MODEL_NAME,
    ADAPTERS_DIR,
    TRAIN_CSV,
    TEST_CSV
)
from backend.ml_pipeline.data_loader import load_data, prepare_hf_dataset
from backend.ml_pipeline.utils import format_training_example
from backend.models.schemas import TrainRequest


def train_lora(request: TrainRequest):
    """
    Execute a LoRA training run based on the request parameters.
    """
    output_dir = os.path.join(ADAPTERS_DIR, request.run_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Starting training run: {request.run_name}")
    print(f"Loading data from {TRAIN_CSV}")
    train_df, _ = load_data(str(TRAIN_CSV), str(TEST_CSV))

    # Optional: limit dataset size for fast testing if needed, but normally use all
    # train_df = train_df.head(100)
    
    hf_dataset = prepare_hf_dataset(train_df, request.train_split_ratio)

    def formatting_prompts_func(example):
        output_texts = []
        for i in range(len(example['prompt'])):
            text = format_training_example(
                raw_prompt=example['prompt'][i],
                answer=str(example['answer'][i]),
                template_key=request.prompt_template
            )
            output_texts.append(text)
        return output_texts

    print(f"Loading tokenizer for {BASE_MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading model {BASE_MODEL_NAME}")
    # In a real environment with Blackwell GPUs, we might use bfloat16 or 4-bit quantization
    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL_NAME,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    
    # model = prepare_model_for_kbit_training(model)

    print("Setting up LoRA configuration")
    peft_config = LoraConfig(
        r=request.lora_rank,
        lora_alpha=request.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=request.target_modules
    )

    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=output_dir,
        per_device_train_batch_size=request.batch_size,
        gradient_accumulation_steps=4,
        learning_rate=request.learning_rate,
        logging_steps=10,
        num_train_epochs=request.num_epochs,
        evaluation_strategy="steps" if request.train_split_ratio < 1.0 else "no",
        eval_steps=50,
        save_strategy="epoch",
        optim="paged_adamw_32bit",
        bf16=True,  # Assuming Ampere/Hopper/Blackwell
        max_grad_norm=0.3,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        report_to="none" # disable wandb/tensorboard for simple tracking
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=hf_dataset["train"],
        eval_dataset=hf_dataset.get("validation", None),
        peft_config=peft_config,
        max_seq_length=request.max_seq_length,
        tokenizer=tokenizer,
        args=training_args,
        formatting_func=formatting_prompts_func,
    )

    print("Starting trainer.train()")
    trainer.train()

    print(f"Saving final adapter to {output_dir}")
    trainer.model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("Training complete.")

    return output_dir
