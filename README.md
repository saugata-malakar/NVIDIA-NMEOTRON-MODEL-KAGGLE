# NVIDIA Nemotron Model Reasoning Challenge

> Advance reasoning techniques using NVIDIA Nemotron open models on a novel benchmark.

## Quick Start

### Prerequisites
- Python 3.10+
- NVIDIA GPU with ≥24GB VRAM (RTX 4090, A100, or Blackwell RTX PRO 6000)
- CUDA 12.x
- Node.js 18+ (for frontend)

### 1. Backend Setup

```powershell
# From project root
pip install -r backend/requirements.txt

# Copy and configure environment
copy backend\.env.example backend\.env
# Edit .env with your HF_TOKEN

# Start the API server from the project root
python -m uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### 2. Frontend Setup

```powershell
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173** to access the dashboard.

---

## Project Structure

```
nvidia-nemotron-model-reasoning-challenge/
│
├── train.csv                          # Competition training data (69K samples)
├── test.csv                           # Competition test data
├── ARCHITECTURE.md                    # System architecture document
├── DESIGN.md                          # UI/UX design guidelines
│
├── backend/
│   ├── main.py                        # FastAPI entrypoint
│   ├── requirements.txt               # Python dependencies
│   ├── .env.example                   # Environment template
│   │
│   ├── core/
│   │   ├── config.py                  # Central configuration
│   │   └── gpu_utils.py               # GPU detection & VRAM estimation
│   │
│   ├── models/
│   │   └── schemas.py                 # Pydantic request/response schemas
│   │
│   ├── api/
│   │   └── routes.py                  # All API endpoints (15+)
│   │
│   └── ml_pipeline/
│       ├── model_loader.py            # HF / Unsloth / vLLM loaders
│       ├── data_loader.py             # CSV → HF Dataset conversion
│       ├── data_prep.py               # Task classification, filtering, JSONL
│       ├── task_solvers.py            # Algorithmic solvers for 6 task types
│       ├── prompt_strategies.py       # CoT, few-shot, self-consistency, toggles
│       ├── utils.py                   # \boxed{} extraction, answer comparison
│       ├── baseline.py                # Zero-shot baseline testing
│       ├── train.py                   # Standard HF LoRA training
│       ├── unsloth_trainer.py         # Unsloth-optimized LoRA training
│       ├── rl_trainer.py              # DPO + RLVR (PPO) training
│       ├── evaluate.py                # vLLM inference evaluation
│       ├── metrics.py                 # Kaggle-compatible metric & reporting
│       ├── inference_server.py        # Singleton vLLM inference engine
│       ├── submission.py              # Adapter validation & zip packaging
│       ├── notebook_generator.py      # Kaggle notebook & writeup generator
│       └── pipeline.py               # End-to-end orchestration
│
└── frontend/
    ├── index.html
    ├── package.json
    ├── vite.config.ts
    └── src/
        ├── main.tsx
        ├── App.tsx
        ├── index.css
        └── components/
            ├── Dashboard.tsx
            └── TrainingForm.tsx
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Health check |
| GET | `/api/environment` | GPU & package info |
| GET | `/api/vram-estimate` | VRAM usage estimate |
| GET | `/api/datasets/{name}` | Preview train/test data |
| GET | `/api/datasets/analyze` | Task distribution analysis |
| POST | `/api/data/prepare` | Data curation pipeline |
| POST | `/api/baseline/test` | Zero-shot baseline |
| POST | `/api/baseline/compare-prompts` | Prompt template comparison |
| POST | `/api/train` | Standard LoRA training |
| POST | `/api/train/unsloth` | Unsloth-optimized training |
| POST | `/api/train/dpo` | DPO preference training |
| POST | `/api/train/rlvr` | RLVR reward training |
| POST | `/api/evaluate` | vLLM evaluation |
| POST | `/api/submission/create` | Package submission.zip |
| GET | `/api/adapters` | List trained adapters |
| GET | `/api/submissions` | List submission zips |
| GET | `/api/jobs` | List all jobs |
| GET | `/api/jobs/{id}` | Job status |

---

## Competition Workflow

### Step 1: Analyze Data
```python
from backend.ml_pipeline.data_prep import analyze_dataset
stats = analyze_dataset()
```

### Step 2: Prepare Curated Training Data
```python
from backend.ml_pipeline.data_prep import prepare_training_data
path = prepare_training_data(balance=True, samples_per_task=2000)
```

### Step 3: Run Baseline
```python
from backend.ml_pipeline.baseline import run_baseline_test
result = run_baseline_test(max_samples=100)
```

### Step 4: Train LoRA Adapter
```python
from backend.ml_pipeline.unsloth_trainer import train_with_unsloth
adapter_dir = train_with_unsloth(
    run_name="exp_001",
    lora_rank=32,
    learning_rate=2e-4,
    num_epochs=3,
)
```

### Step 5: Evaluate
```python
from backend.ml_pipeline.evaluate import run_evaluation
import pandas as pd
df = pd.read_csv("train.csv").head(200)
accuracy, correct, total = run_evaluation(adapter_dir, df)
```

### Step 6: Package & Submit
```python
from backend.ml_pipeline.submission import create_submission_zip
zip_path = create_submission_zip(adapter_dir)
```

---

## Competition Parameters
| Parameter | Value |
|-----------|-------|
| Base Model | `nvidia/Nemotron-3-Nano-30B` |
| Max LoRA Rank | 32 |
| Max Tokens | 7680 |
| Temperature | 0.0 |
| Top-p | 1.0 |
| Max Model Length | 8192 |
| GPU Memory Utilization | 0.85 |
| Answer Format | `\boxed{}` |
| Numerical Tolerance | 0.01 (relative) |

---

## License
This project is built for the NVIDIA Nemotron Model Reasoning Challenge on Kaggle.
