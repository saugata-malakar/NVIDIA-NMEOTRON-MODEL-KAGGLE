# NVIDIA Nemotron Model Reasoning Challenge Architecture

## 1. System Overview

This project aims to tackle the NVIDIA Nemotron Model Reasoning Challenge by creating a robust ML pipeline for LoRA fine-tuning of the Nemotron-3-Nano-30B model, accompanied by a comprehensive Frontend and Backend infrastructure. This full-stack application allows researchers and developers to manage datasets, orchestrate training pipelines, evaluate model reasoning accuracy, and visualize results seamlessly.

## 2. Technology Stack

### Machine Learning & Data Pipeline
* **Base Model:** NVIDIA Nemotron-3-Nano-30B
* **Inference Engine:** vLLM
* **Fine-Tuning Framework:** Hugging Face `transformers`, `peft` (Parameter-Efficient Fine-Tuning for LoRA), `trl`, and `unsloth` (for optimized training)
* **Compute Environment:** Google Cloud G4 VMs (NVIDIA RTX PRO 6000 Blackwell)
* **Data Processing:** `pandas`, `datasets` (Hugging Face)
* **Evaluation Metric:** Custom NVIDIA Nemotron Metric (Accuracy with `\boxed{}` LaTeX extraction)

### Backend (API & Orchestration)
* **Framework:** FastAPI (Python)
* **Task Queue / Asynchronous Processing:** Celery + Redis (for handling long-running LoRA training tasks)
* **Database:** PostgreSQL (for storing job metadata, user profiles, and model evaluation metrics)
* **ORM:** SQLAlchemy
* **Authentication:** JWT (JSON Web Tokens)
* **Environment Management:** Python `dotenv`

### Frontend (UI/UX)
* **Framework:** React.js (via Vite)
* **State Management:** Zustand or Redux Toolkit
* **Styling:** Vanilla CSS (following modern, glassmorphism, and dynamic animation aesthetics)
* **Data Fetching:** Axios / React Query
* **Charts & Visualization:** Recharts or Chart.js for displaying training loss and evaluation metrics

## 3. Directory Structure

```text
nvidia-nemotron-model-reasoning-challenge/
├── train.csv                # Provided Training Dataset
├── test.csv                 # Provided Test Dataset
├── ARCHITECTURE.md          # Project Architecture and Tech Stack
├── DESIGN.md                # UI/UX Design Guidelines and Philosophy
├── backend/                 # API and Training Orchestration
│   ├── main.py              # FastAPI Application Entrypoint
│   ├── api/                 # API Routes (training, inference, data)
│   ├── core/                # Config, Security, DB Connections
│   ├── models/              # SQLAlchemy Database Models
│   ├── ml_pipeline/         # Machine Learning Code
│   │   ├── data_loader.py   # Data preparation and tokenization
│   │   ├── train.py         # LoRA Training script using peft/unsloth
│   │   ├── evaluate.py      # vLLM inference and \boxed{} metric logic
│   │   └── utils.py         # Prompt engineering and heuristics
│   ├── celery_worker.py     # Celery worker for async training
│   └── requirements.txt     # Python Dependencies
├── frontend/                # React UI Application
│   ├── index.html           # HTML Entrypoint
│   ├── vite.config.ts       # Vite Configuration
│   ├── src/                 # Application Source Code
│   │   ├── main.tsx         # React DOM Render
│   │   ├── App.tsx          # Main Component and Routing
│   │   ├── index.css        # Global Styles, Tokens, Glassmorphism
│   │   ├── components/      # Reusable UI Components
│   │   ├── pages/           # Page Layouts (Dashboard, Training, Eval)
│   │   ├── services/        # API Integration (Axios)
│   │   └── store/           # Zustand state management
│   └── package.json         # Node.js Dependencies
└── README.md                # Project setup instructions
```

## 4. Sub-System Details

### 4.1. The ML Pipeline
The core of the challenge requires producing a LoRA adapter (rank <= 32). The ML pipeline will feature:
1. **Prompt Formatting:** Standardizing prompts to encourage the model to wrap answers in `\boxed{}`.
2. **LoRA Fine-tuning:** Using `peft` and optionally `unsloth` for high-speed training on NVIDIA Blackwell GPUs, targeting specific attention layers.
3. **vLLM Inference Server:** Using vLLM to serve the base model + LoRA adapter efficiently.
4. **Metric Evaluator:** Regex-based extraction of the `\boxed{}` content with fallback heuristics, measuring relative numerical tolerance.

### 4.2. Backend APIs
The FastAPI backend will expose the following endpoints:
* `POST /api/train`: Trigger an asynchronous Celery task to begin a LoRA fine-tuning run.
* `GET /api/jobs/{job_id}`: Poll the status of a training job.
* `POST /api/evaluate`: Submit a trained LoRA adapter to be evaluated against `test.csv` via vLLM.
* `GET /api/leaderboard`: Fetch internal tracking metrics to compare different LoRA experiments.

### 4.3. Frontend App
The Frontend will act as an administrative dashboard:
* **Experiment Dashboard:** View all ongoing and completed LoRA training runs.
* **Training Interface:** Configure hyperparameters (learning rate, LoRA rank <= 32, max tokens) and trigger runs.
* **Evaluation Viewer:** See side-by-side comparisons of model outputs vs ground truth.
