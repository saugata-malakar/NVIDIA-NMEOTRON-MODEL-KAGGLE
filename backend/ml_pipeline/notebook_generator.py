"""
Kaggle notebook generator.
Creates a self-contained Python notebook (.py or .ipynb) that can
be uploaded directly to Kaggle for submission.
"""
import json
import os
from pathlib import Path
from backend.core.config import BASE_MODEL_NAME, SUBMISSIONS_DIR


def generate_kaggle_notebook(
    adapter_dir: str,
    output_path: str = None,
    run_name: str = "nemotron_submission",
) -> str:
    """
    Generate a Kaggle-compatible submission notebook.
    This notebook:
      1. Installs dependencies
      2. Loads the base Nemotron model with the LoRA adapter
      3. Runs inference on the test set
      4. Extracts \\boxed{} answers
      5. Produces a submission CSV
    """
    if output_path is None:
        output_path = str(SUBMISSIONS_DIR / f"{run_name}_notebook.ipynb")

    notebook = {
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.10.0"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4,
        "cells": [
            _markdown_cell(
                f"# NVIDIA Nemotron Model Reasoning Challenge\n"
                f"## Submission: {run_name}\n\n"
                f"Base Model: `{BASE_MODEL_NAME}`\n"
                f"Adapter: `{adapter_dir}`"
            ),
            _code_cell(
                "# Install dependencies\n"
                "!pip install -q vllm peft transformers torch"
            ),
            _code_cell(
                "import os\n"
                "import re\n"
                "import pandas as pd\n"
                "from vllm import LLM, SamplingParams\n"
                "from vllm.lora.request import LoRARequest\n\n"
                "# Configuration — matches Kaggle evaluation environment\n"
                f'BASE_MODEL = "{BASE_MODEL_NAME}"\n'
                f'ADAPTER_PATH = "/kaggle/input/lora-adapter"  # Upload your adapter here\n'
                "MAX_TOKENS = 7680\n"
                "TOP_P = 1.0\n"
                "TEMPERATURE = 0.0\n"
                "MAX_MODEL_LEN = 8192\n"
                "GPU_MEM_UTIL = 0.85\n"
            ),
            _markdown_cell("## Load Model & Adapter"),
            _code_cell(
                "llm = LLM(\n"
                "    model=BASE_MODEL,\n"
                "    enable_lora=True,\n"
                "    max_lora_rank=32,\n"
                "    max_model_len=MAX_MODEL_LEN,\n"
                "    gpu_memory_utilization=GPU_MEM_UTIL,\n"
                "    trust_remote_code=True,\n"
                ")\n\n"
                "sampling_params = SamplingParams(\n"
                "    temperature=TEMPERATURE,\n"
                "    top_p=TOP_P,\n"
                "    max_tokens=MAX_TOKENS,\n"
                '    stop=["<|end|>"],\n'
                ")\n\n"
                'lora_request = LoRARequest("submission_adapter", 1, ADAPTER_PATH)\n'
                'print("Model and adapter loaded.")'
            ),
            _markdown_cell("## Load Test Data"),
            _code_cell(
                'test_df = pd.read_csv("/kaggle/input/nvidia-nemotron-model-reasoning-challenge/test.csv")\n'
                "print(f\"Test samples: {len(test_df)}\")\n"
                "test_df.head()"
            ),
            _markdown_cell("## Format Prompts"),
            _code_cell(
                "SYSTEM_PROMPT = (\n"
                '    "You are a precise reasoning assistant. Think step-by-step "\n'
                '    "and place your final answer inside \\\\boxed{}."\n'
                ")\n\n"
                "def format_prompt(raw_prompt):\n"
                '    return (\n'
                '        f"<|system|>\\n{SYSTEM_PROMPT}\\n<|end|>\\n"\n'
                '        f"<|user|>\\n{raw_prompt}\\n<|end|>\\n"\n'
                '        f"<|assistant|>\\n"\n'
                "    )\n\n"
                'prompts = [format_prompt(row["prompt"]) for _, row in test_df.iterrows()]\n'
                "print(f\"Formatted {len(prompts)} prompts\")"
            ),
            _markdown_cell("## Run Inference"),
            _code_cell(
                "outputs = llm.generate(prompts, sampling_params, lora_request=lora_request)\n"
                "print(f\"Generated {len(outputs)} responses\")"
            ),
            _markdown_cell("## Extract Answers"),
            _code_cell(
                "def extract_boxed(text):\n"
                '    pattern = r\'\\\\boxed\\{([^{}]*(?:\\{[^{}]*\\}[^{}]*)*)\\}\'\n'
                "    matches = re.findall(pattern, text)\n"
                "    if matches:\n"
                "        return matches[-1].strip()\n"
                '    simple = re.findall(r\'\\\\boxed\\{(.+?)\\}\', text, re.DOTALL)\n'
                "    if simple:\n"
                "        return simple[-1].strip()\n"
                "    return None\n\n"
                "def extract_fallback(text):\n"
                '    patterns = [\n'
                '        r\'[Tt]he\\s+(?:final\\s+)?answer\\s+is[:\\s]+(.+?)(?:\\.|$)\',\n'
                '        r\'[Aa]nswer[:\\s]+(.+?)(?:\\.|$)\',\n'
                '    ]\n'
                "    for pat in patterns:\n"
                "        m = re.search(pat, text, re.MULTILINE)\n"
                "        if m:\n"
                "            return m.group(1).strip()\n"
                '    numbers = re.findall(r\'[\\d]+\\.?[\\d]*\', text)\n'
                "    if numbers:\n"
                "        return numbers[-1]\n"
                "    return \"\"\n\n"
                "def extract_answer(text):\n"
                "    ans = extract_boxed(text)\n"
                "    if ans is not None:\n"
                "        return ans\n"
                "    return extract_fallback(text)\n\n"
                "predictions = []\n"
                "for output in outputs:\n"
                "    text = output.outputs[0].text\n"
                "    answer = extract_answer(text)\n"
                "    predictions.append(answer if answer else \"\")\n\n"
                "print(f\"Extracted {sum(1 for p in predictions if p)} answers out of {len(predictions)}\")"
            ),
            _markdown_cell("## Create Submission"),
            _code_cell(
                "submission = pd.DataFrame({\n"
                '    "id": test_df["id"],\n'
                '    "answer": predictions,\n'
                "})\n\n"
                'submission.to_csv("submission.csv", index=False)\n'
                "print(\"Submission saved!\")\n"
                "submission.head(10)"
            ),
        ]
    }

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=2)

    print(f"[Notebook] Generated Kaggle notebook: {output_path}")
    return output_path


def _markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [source],
    }


def _code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [source],
    }


def generate_writeup(
    run_name: str,
    results: dict,
    output_path: str = None,
) -> str:
    """
    Generate a competition write-up markdown document
    required for prize eligibility.
    """
    if output_path is None:
        output_path = str(SUBMISSIONS_DIR / f"{run_name}_writeup.md")

    accuracy = results.get("evaluation", {}).get("accuracy", 0)
    correct = results.get("evaluation", {}).get("correct", 0)
    total = results.get("evaluation", {}).get("total", 0)

    content = f"""# NVIDIA Nemotron Model Reasoning Challenge — Solution Write-Up

## Run: {run_name}

### Overview
This submission uses a LoRA fine-tuned adapter for the **{BASE_MODEL_NAME}** base model,
trained on the competition reasoning benchmark.

### Approach

#### 1. Data Preparation
- Task classification into 6 categories (bit manipulation, encryption, numeral conversion, unit conversion, gravity, equation transforms)
- Quality filtering and balanced sampling across task types
- Chain-of-thought reasoning chain augmentation

#### 2. Training
- **Framework:** Unsloth + TRL SFTTrainer
- **LoRA Configuration:** rank=32, alpha=32, target_modules=[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
- **Hyperparameters:** lr=2e-4, epochs=3, batch_size=2 (gradient accumulation 4x)
- **Quantization:** 4-bit NF4 via bitsandbytes
- **Optimizations:** Unsloth gradient checkpointing, sequence packing

#### 3. Evaluation
- **Metric:** Kaggle-compatible \\\\boxed{{}} extraction with fallback heuristics
- **Tolerance:** Relative numerical tolerance of 0.01
- **Result:** Accuracy = {accuracy:.4f} ({correct}/{total})

#### 4. Prompt Engineering
- System prompt optimized for step-by-step reasoning
- \\\\boxed{{}} formatting instruction in system message
- Task-specific few-shot examples for difficult categories

### Results
| Metric | Value |
|--------|-------|
| Accuracy | {accuracy:.4f} |
| Correct | {correct} |
| Total | {total} |

### Reproducibility
All code is available in the accompanying Kaggle notebook.
Training can be reproduced using the provided configuration files.
"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)

    print(f"[Writeup] Generated: {output_path}")
    return output_path
