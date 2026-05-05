# NVIDIA Nemotron Model Reasoning Challenge - UI/UX Design Guidelines

## 1. Design Philosophy

The Nemotron Management Platform is designed with the primary goal of providing researchers and machine learning engineers an intuitive, yet highly powerful interface for monitoring, training, and evaluating language models. The aesthetic should be **modern, technical, yet highly polished and "premium"**, heavily drawing from glassmorphism, dynamic animations, and high-contrast dark modes, fitting for an advanced AI/ML dashboard.

## 2. Core Aesthetics & Visual Identity

### 2.1. Color Palette (Dark Theme First)
*   **Backgrounds:** Deep, rich dark blues to pure blacks (e.g., `#0B0F19`, `#111827`).
*   **Surface/Cards:** Slightly lighter shades with opacity and blur (Glassmorphism) (e.g., `rgba(31, 41, 55, 0.7)` with `backdrop-filter: blur(12px)`).
*   **Primary Accents:** NVIDIA Green (`#76B900`) for primary actions, success states, and branding highlights, symbolizing performance and compute.
*   **Secondary Accents:** Electric Blue (`#3B82F6`) or vibrant Purples for secondary actions and active states.
*   **Text:** High legibility contrasts. Primary text (`#F9FAFB`), Secondary text (`#9CA3AF`).

### 2.2. Typography
*   **Primary Font:** `Inter` or `Geist` for a clean, modern, and highly readable sans-serif look.
*   **Monospace Font:** `Fira Code` or `JetBrains Mono` for displaying code snippets, prompt templates, JSON outputs, and metric numbers (e.g., Loss, Accuracy).

### 2.3. Glassmorphism & Depth
*   Use semi-transparent panels with background blur to create depth and hierarchy without relying on harsh borders.
*   Subtle inner shadows or glowing borders on active elements.

### 2.4. Micro-Animations & Interactivity
*   **Hover Effects:** Buttons and interactive cards should gently scale up (e.g., `transform: scale(1.02)`) and brighten on hover.
*   **Transitions:** Smooth transitions for state changes (e.g., `transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1)`).
*   **Loading States:** Pulsing skeletons or dynamic spinner animations that utilize the NVIDIA green accent.

## 3. UI Components & Layouts

### 3.1. Main Dashboard Layout
*   **Sidebar Navigation:** Collapsible left sidebar for routing (Dashboard, Datasets, Training Runs, Evaluation, Settings).
*   **Top App Bar:** Minimalist top bar showing current project/competition context, server status (e.g., "G4 VM: Online"), and user profile.
*   **Main Content Area:** A grid-based responsive layout for displaying widgets and cards.

### 3.2. Key Screens

#### A. Training Dashboard
*   **Run History Table:** A sleek table showing past LoRA training runs, displaying columns like Run ID, Base Model, Rank, Learning Rate, Epochs, Final Loss, and Status.
*   **Live Metrics Card:** A real-time updating chart (using Recharts) showing the Training Loss and Evaluation Loss curves.
*   **New Run Modal:** A visually distinct modal with form fields to start a new fine-tuning run. Inputs include hyperparameter sliders.

#### B. Dataset Management
*   **Data Table:** A rich data grid displaying rows from `train.csv` and `test.csv`.
*   **Prompt Preview:** A side-panel that reveals how a specific row in the dataset translates into the final prompt sent to the Nemotron model.

#### C. Evaluation Interface
*   **Side-by-Side Comparison:** A view showing the model's generated text against the ground truth answer.
*   **Regex / \boxed{} Highlighter:** Visual highlighting of the extracted final answer from the model's output to easily debug extraction failures.

## 4. Interaction Guidelines
*   **Feedback:** Every user action (starting training, stopping a job, saving config) must be accompanied by immediate visual feedback (toast notifications, state changes).
*   **Error States:** Clear, descriptive error messages with actionable next steps (e.g., "CUDA Out of Memory - Try reducing LoRA rank or batch size").
