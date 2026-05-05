"""
Core configuration for the Nemotron Reasoning Challenge backend.
Loads environment variables and defines global constants.
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent.parent.parent  # project root
DATA_DIR = BASE_DIR
TRAIN_CSV = DATA_DIR / "train.csv"
TEST_CSV = DATA_DIR / "test.csv"
ADAPTERS_DIR = BASE_DIR / "adapters"
ADAPTERS_DIR.mkdir(exist_ok=True)
SUBMISSIONS_DIR = BASE_DIR / "submissions"
SUBMISSIONS_DIR.mkdir(exist_ok=True)

# ── Model ──────────────────────────────────────────────────────────────
BASE_MODEL_NAME = os.getenv("BASE_MODEL_NAME", "nvidia/Nemotron-3-Nano-30B-A3B-FP8")
DEFAULT_LORA_RANK = int(os.getenv("DEFAULT_LORA_RANK", "32"))
MAX_LORA_RANK = 32
DEFAULT_LORA_ALPHA = int(os.getenv("DEFAULT_LORA_ALPHA", "32"))
DEFAULT_LEARNING_RATE = float(os.getenv("DEFAULT_LEARNING_RATE", "1e-4"))
DEFAULT_EPOCHS = int(os.getenv("DEFAULT_EPOCHS", "3"))
DEFAULT_BATCH_SIZE = int(os.getenv("DEFAULT_BATCH_SIZE", "4"))
DEFAULT_MAX_SEQ_LEN = int(os.getenv("DEFAULT_MAX_SEQ_LEN", "8192"))

# ── vLLM Inference ─────────────────────────────────────────────────────
VLLM_MAX_TOKENS = 7680
VLLM_TOP_P = 1.0
VLLM_TEMPERATURE = 0.0
VLLM_MAX_NUM_SEQS = 64
VLLM_GPU_MEMORY_UTILIZATION = 0.85
VLLM_MAX_MODEL_LEN = 8192

# ── Server ─────────────────────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
CORS_ORIGINS = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:3000").split(",")
