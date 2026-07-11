# 📖 StoryWeaver
A story generation pipeline built using multiple fine-tuned language models that are merged into a single 16-bit model for inference. The project supports dynamic story generation, panel creation, dialogue generation, and evaluation using several quality metrics.

### Intelligent Multi-LLM Story Generation System

StoryWeaver is an AI-powered storytelling framework designed to generate coherent, emotionally engaging, and structured stories using multiple fine-tuned Large Language Models (LLMs). The project combines several specialized models into a unified 16-bit inference model capable of producing multi-panel narratives with dialogues, scene descriptions, and character interactions.

---

## 🚀 Overview

The objective of this project is to build an intelligent story generation system that can:

- Generate coherent and emotionally expressive stories
- Produce structured outputs consisting of panels, scenes, and dialogues
- Merge multiple fine-tuned language models into a single inference model
- Support GPU and CPU inference
- Support bilingual (English & Hindi) story generation
- Evaluate generated stories using both qualitative and quantitative metrics

---

# Project Architecture

```
Base Models
     │
     ▼
Stage 2 Fine-Tuning
     │
     ▼
Model Merging
     │
     ▼
16-bit Merged Model
     │
     ▼
Story Generation
```

The workflow begins with selecting pretrained language models. Each model is fine-tuned for storytelling tasks before being merged into a unified inference model capable of generating high-quality structured narratives.

---

# 🎯 Project Objectives

- Develop a multi-model story generation pipeline
- Fine-tune multiple open-source LLMs for storytelling
- Merge fine-tuned models into a unified model
- Generate structured stories containing:
  - Panels
  - Dialogues
  - Scene descriptions
  - Character interactions
- Evaluate generated stories using multiple NLP metrics
- Support GPU and CPU inference
- Enable bilingual story generation

---

# 🤖 Models Used

| Model | Base Repository | Purpose |
|--------|----------------|---------|
| Llama | `Qwen/Qwen2.5-1.5B-Instruct` | Story generation & narrative planning |
| Tiny | `Qwen/Qwen2.5-0.5B-Instruct` | Lightweight CPU inference |

---

# ⚙️ Model Configuration

- Context window: **4K – 32K tokens**
- Instruction tuned
- Chat-template prompting
- Quantized deployment support
- Non-quantized deployment support

---

# 📂 Project Structure

```
StoryWeaver/
│
├── stage2_finetuned/
│   
├── stage2_merged/
│   
├── ref_human/
│
├── Knowledge Graph/
│   ├── best_params.env
│   ├── knowledge_graph.py
│
├── train_storyweaver.py
│
├── batch_generate.py
│
├── story_gen.py
│
├── evaluate.py
│
├── translate_layer.py
│
├── requirements.txt
│
├── storyweaver_train.jsonl
│
├── evaluate_models.py
│
├── .env
│
└── README.md
```

---

# ✅ Work Completed

## 1. Model Fine-Tuning

- Fine-tuning pipeline implemented
- Story-specific instruction tuning
- Multiple checkpoints generated
- Model retrained three times for improved evaluation metrics

---

## 2. Model Merging

Features:

- Merge multiple fine-tuned checkpoints
- Generate unified 16-bit inference model
- Improved generation quality

---

## 3. Story Generation Pipeline

Implemented using:

```
story_gen.py
```

Current capabilities include:

- Prompt-based story generation
- Scene creation
- Dialogue generation
- Character interaction
- Multi-panel story generation

---

## 4. Output Generation

Example structure:

```json
{
  "title": "...",
  "panels": [
    {
      "scene": "...",
      "dialogues": [],
      "characters": []
    }
  ]
}
```

## 5. Dataset generation 
Dataset has been generated using Claude.ai having 121 examples to train the model.
Avaliable in storyweaver_train.jsonl

---
# Project Setup

### 1. Clone the repository

```bash
git clone https://github.com/er-ishita/StoryWeaver
cd StoryWeaver
```

---

### 2. Create a virtual environment

```bash
python -m venv mw311
```

---

### 3. Activate the virtual environment

**Windows (PowerShell)**

```powershell
mw311\Scripts\Activate.ps1
```

**Windows (Command Prompt)**

```cmd
mw311\Scripts\activate.bat
```

**Linux / macOS**

```bash
source mw311/bin/activate
```

---

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

---

### 5. Install Triton (Windows only)

```bash
pip install triton-windows==3.2.0.post17
```

---

### 6. Download NLTK resources

```bash
python -c "import nltk; nltk.download('punkt'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

---

### 7. Verify installation

```bash
python -c "import torch; print(torch.__version__)"
python -c "from transformers import AutoTokenizer; print('Transformers OK')"
python -c "from unsloth import FastLanguageModel; print('Unsloth OK')"
```

---

### 8. GPU verification (optional)

```bash
nvidia-smi
```

Expected output should show your NVIDIA GPU and CUDA version.

---

### 9. Training

```bash
python train_moodweaver.py \
    --data moodweaver_stage2_train_v2.jsonl \
    --epochs 6
```

---

### 10. Merge the LoRA adapter

```bash
python train_moodweaver.py \
    --merge_only \
    --out moodweaver_stage2_finetuned \
    --merged_out moodweaver_stage2_merged
```

---

### 11. Generate evaluation stories

```bash
python batch_generate.py \
    --models finetuned \
    --runs 30
```

---

### 12. Evaluate the models

```bash
python evaluate_models.py \
    eval_set_finetuned \
    eval_set_llama \
    eval_set_mistral \
    --refs-human ref_human
```

---

# 📊 Evaluation Framework

Implemented in:

```
evaluate.py
```

Supports:

- Rule-based validation
- Hallucination detection
- Perplexity
- ROUGE
- BERTScore
- Model comparison

---

# 🧠 Knowledge Graph Based Parameter Search

A custom optimization pipeline was developed to identify the best inference parameters.

### Workflow

- Generate stories
- Evaluate metrics
- Store results as JSON
- Create graph nodes
- Build knowledge tree
- Recommend optimal parameters

More than **60 experiments** were conducted by varying:

- Temperature
- Top-p
- Repetition penalty
- Maximum tokens
- Story emotion

---

# 📈 Parameter Search Results

## Experiment Summary

| Metric | Value |
|---------|------:|
| Total Experiments | 60 |
| Valid JSON | 23 (38%) |
| Average Composite Score | 22.5 |
| Rule Pass Rate | 22.5% |
| Hallucination Average | 77.3% |
| Average Generation Time | 45.1 sec |
| Best Composite Score | 92.8 |

---

## Parameter Sensitivity

| Parameter | Correlation | Observation |
|-----------|------------:|-------------|
| Repetition Penalty | -0.7853 | Lower values perform better |
| Top-p | -0.2300 | Minimal impact |
| Temperature | -0.1334 | Minimal impact |
| Max Tokens | 0.0377 | Negligible impact |

---

## Best Parameters by Emotion

| Emotion | Temp | Top-p | Repetition | Max Tokens | Score |
|----------|-----:|------:|-----------:|-----------:|------:|
| Angry | 0.60 | 0.90 | 1.00 | 160 | 52.8 |
| Anxious | 1.00 | 0.70 | 1.10 | 100 | 92.8 |
| Grief | 0.95 | 0.70 | 1.05 | 180 | 82.4 |
| Happy | 0.50 | 0.95 | 1.10 | 160 | 58.4 |
| Sad | 0.50 | 0.95 | 1.10 | 250 | 92.8 |
| Tired | 0.55 | 0.88 | 1.20 | 220 | 68.0 |

---

## Recommended Static Parameters

```env
TEMPERATURE=0.9
TOP_P=0.7
REPETITION_PENALTY=1.1
MAX_TOKENS_PER_PANEL=160
```

---

# 🇮🇳 Hindi Story Generation

Hindi generation support has been added using the **IndieComicTrans Toolkit**.

### Translation Comparison

| Metric | IndicTrans2 | Google Translate |
|---------|------------:|-----------------:|
| Stories | 30 | 30 |
| Devanagari Ratio | 0.9452 | **0.9681** |
| Untranslated Ratio | 0.0225 | **0.0000** |
| Character Length Ratio | 1.0 | 1.0 |
| Time / Story | 30.79 s | **19.36 s** |

---

# 📈 Model Evaluation

Reference: **Human-written stories**

| Metric | Merged Model | Qwen-1.5B | Better |
|---------|-------------:|----------:|--------|
| Rule Pass | **1.000** | 1.000 | Tie |
| Motif Adherence | **0.385** | 0.246 | Merged |
| Emotion Leak ↓ | 0.014 | **0.009** | Qwen |
| Distinct-3 | **93.99** | 93.73 | Merged |
| Self-BLEU ↓ | **26.24** | 29.14 | Merged |
| Lexical Repetition ↓ | **0.00** | 1.30 | Merged |
| Avg Words | **221.7** | 182.2 | Merged |
| Condition Accuracy | 0.367 | **0.567** | Qwen |
| Perplexity ↓ | **16.02** | 17.08 | Merged |
| ROUGE-1 | **32.17** | 30.72 | Merged |
| ROUGE-2 | 4.23 | **4.89** | Qwen |
| ROUGE-L | 12.60 | **13.94** | Qwen |
| METEOR | **18.50** | 16.16 | Merged |
| BERTScore-F1 | **84.22** | 83.99 | Merged |
| Corpus BLEU | **7.04** | 6.34 | Merged |

Our model beats the baseline qwen1.5B in 10/14 checks.

---

# 🔬 Metrics Used

The evaluation framework supports:

- ROUGE-L
- ROUGE-1
- ROUGE-2
- METEOR
- BERTScore
- Perplexity
- BLEU
- Rule-based validation
- Hallucination detection

---

# 💻 Requirements

- Python 3.10
- PyTorch
- Transformers
- Accelerate
- PEFT
- Hugging Face Datasets

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 🖥 Hardware Support

## GPU

- CUDA 12.1
- Optimized training
- Optimized inference

## CPU

Tiny model support for:

- Rapid experimentation
- Lightweight deployment

---

# 📦 Model Downloads

Pretrained merged models are available here:

**Google Drive**

https://drive.google.com/drive/folders/11iTLqizx2rOP8t4RfgnbIm3FeFSg3Tsw

---

# 🔗 Repository

GitHub Repository:

https://github.com/er-ishita/StoryWeaver

---
 