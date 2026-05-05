"""
Submission packaging utilities.
Produces a submission.zip containing the LoRA adapter files
(adapter_model.safetensors, adapter_config.json, etc.)
ready for Kaggle upload.
"""
import os
import json
import zipfile
import shutil
from pathlib import Path
from typing import Optional
from backend.core.config import ADAPTERS_DIR, SUBMISSIONS_DIR


REQUIRED_FILES = [
    "adapter_config.json",
]

OPTIONAL_FILES = [
    "adapter_model.safetensors",
    "adapter_model.bin",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer.model",
]


def validate_adapter(adapter_dir: str) -> dict:
    """
    Validate that an adapter directory has all required files
    and that adapter_config.json meets competition constraints.
    """
    adapter_path = Path(adapter_dir)
    issues = []
    info = {}

    # Check required files
    for f in REQUIRED_FILES:
        if not (adapter_path / f).exists():
            issues.append(f"Missing required file: {f}")

    # Check for at least one model file
    has_model = any((adapter_path / f).exists() for f in ["adapter_model.safetensors", "adapter_model.bin"])
    if not has_model:
        issues.append("Missing model weights: need adapter_model.safetensors or adapter_model.bin")

    # Validate adapter_config.json
    config_path = adapter_path / "adapter_config.json"
    if config_path.exists():
        with open(config_path, "r") as f:
            config = json.load(f)

        info["lora_rank"] = config.get("r", "unknown")
        info["lora_alpha"] = config.get("lora_alpha", "unknown")
        info["target_modules"] = config.get("target_modules", [])

        # Competition constraint: max rank 32
        if isinstance(info["lora_rank"], int) and info["lora_rank"] > 32:
            issues.append(f"LoRA rank {info['lora_rank']} exceeds max allowed (32)")

    # List all files in adapter dir
    all_files = [f.name for f in adapter_path.iterdir() if f.is_file()]
    info["files"] = all_files
    info["valid"] = len(issues) == 0
    info["issues"] = issues

    if issues:
        print(f"[Submission] Validation FAILED for {adapter_dir}:")
        for issue in issues:
            print(f"  ✗ {issue}")
    else:
        print(f"[Submission] Validation PASSED for {adapter_dir}")
        print(f"  LoRA rank: {info['lora_rank']}, alpha: {info['lora_alpha']}")
        print(f"  Files: {', '.join(all_files)}")

    return info


def create_submission_zip(
    adapter_dir: str,
    output_name: Optional[str] = None,
) -> str:
    """
    Package a LoRA adapter directory into submission.zip for Kaggle.

    Steps:
    1. Validate the adapter
    2. Create a zip file with all necessary adapter files
    3. Save to submissions/ directory
    """
    validation = validate_adapter(adapter_dir)
    if not validation["valid"]:
        raise ValueError(
            f"Adapter validation failed:\n" +
            "\n".join(f"  - {i}" for i in validation["issues"])
        )

    adapter_path = Path(adapter_dir)

    if output_name is None:
        output_name = f"submission_{adapter_path.name}"

    zip_path = str(SUBMISSIONS_DIR / f"{output_name}.zip")

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in adapter_path.iterdir():
            if f.is_file():
                zf.write(f, f.name)
                print(f"  Added: {f.name} ({f.stat().st_size / 1024:.1f} KB)")

    zip_size_mb = os.path.getsize(zip_path) / (1024 * 1024)
    print(f"\n[Submission] Created: {zip_path} ({zip_size_mb:.1f} MB)")
    return zip_path


def list_available_adapters() -> list:
    """List all available trained LoRA adapters."""
    adapters = []
    for item in ADAPTERS_DIR.iterdir():
        if item.is_dir():
            config_path = item / "adapter_config.json"
            if config_path.exists():
                with open(config_path, "r") as f:
                    config = json.load(f)
                adapters.append({
                    "name": item.name,
                    "path": str(item),
                    "rank": config.get("r", "?"),
                    "alpha": config.get("lora_alpha", "?"),
                })
    return adapters


def list_submissions() -> list:
    """List all generated submission zip files."""
    submissions = []
    for item in SUBMISSIONS_DIR.iterdir():
        if item.suffix == ".zip":
            submissions.append({
                "name": item.name,
                "path": str(item),
                "size_mb": round(item.stat().st_size / (1024 * 1024), 2),
            })
    return submissions
