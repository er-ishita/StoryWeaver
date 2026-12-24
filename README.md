# StoryWeaver

StoryWeaver turns a premise, a setting, and two characters into a **four- or five-panel comic script**. Each panel pairs a visible action with dialogue and an emotional beat. The output is editable JSON, not rendered artwork.

For example, give Mia a broken violin string minutes before a recital and ask for an arc of **panic → doubt → courage → relief**. StoryWeaver can draft both the action and the dialogue, or write dialogue for a storyboard you supply.

The local model uses **Qwen2.5-0.5B-Instruct** with a **LoRA adapter**. Once the model files are on disk, generation runs offline without an API key or `.env` file.

## Index

- [Features](#features)
- [Quick start](#quick-start)
- [How to run](#how-to-run)
- [Example output](#example-output)
- [Pipeline](#pipeline)
- [Project structure](#project-structure)
- [Training and evaluation](#training-and-evaluation)
- [Troubleshooting](#troubleshooting)

## Features

- **Emotional arcs:** Choose `anxious`, `angry`, `sad`, `grief`, `happy`, or `tired`. Use the default four beats or specify your own sequence.
- **Two-character dialogue:** The first character tells the story from their perspective. Speakers alternate across panels.
- **Two writing modes:** Generate a complete draft from a premise, or keep your own shot descriptions and generate only the dialogue.
- **Draft selection:** In free generation, compare candidate scripts against training visuals and previous runs, then rank them for relevance and repetition.
- **Local training:** Fine-tune the adapter and compare it with the unchanged base model using the included scripts and data.

## Quick start

The commands below use **Windows PowerShell and Python 3.11**. The recorded training run used an NVIDIA RTX 3050 Laptop GPU with 4 GB of VRAM. The loader also supports CPU execution, but CPU performance has not been benchmarked.

### 1. Clone and install

```powershell
git clone https://github.com/er-ishita/StoryWeaver.git
cd StoryWeaver
py -3.11 -m venv .panelenv
$py = '.\.panelenv\Scripts\python.exe'
```

Choose **one** PyTorch build:

```powershell
# NVIDIA GPU with a CUDA 12.4-compatible driver
& $py -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Or, for CPU only
& $py -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining dependencies:

```powershell
& $py -m pip install -r requirements-panels.txt
```

Run all subsequent commands from the repository root. In a new PowerShell session, set `$py = '.\.panelenv\Scripts\python.exe'` again.

### 2. Download the base model once

The loader uses a specific revision from the local Hugging Face cache. This command downloads the same revision used during training:

```powershell
& $py -c "from huggingface_hub import snapshot_download; from panel_model import BASE, REVISION; snapshot_download(BASE, revision=REVISION, allow_patterns=['*.json', '*.safetensors', 'merges.txt'])"
```

### 3. Get the StoryWeaver adapter

**The adapter is not included in Git.** You need both the base model and the adapter. Choose one route:

- **Use pretrained weights:** If you have the Google Drive release, extract the matching configuration and weights into `panel_adapter/` as shown below. The Drive link is not yet published here.
- **Train locally:** Run `& $py train_panels.py` using the included corpus. This creates the adapter directory when a checkpoint improves on the base model.

```text
panel_adapter/
├── adapter_config.json
└── adapter_model.safetensors
```

## How to run

### Generate a complete script

```powershell
& $py -X utf8 generate_panels.py `
  --emotion anxious `
  --scene 'music school' `
  --cast Mia Leo `
  --text 'I broke a violin string minutes before my violin recital.' `
  --seed 81
```

This prints the panels and saves `panel_runs/81.json`. Omit `--seed` for a fresh run. The generator refuses to overwrite an existing output file.

### Write dialogue for a storyboard

Use `--shots` to preserve the action in each panel. Supply one quoted description for each beat, in order.

```powershell
& $py -X utf8 generate_panels.py `
  --emotion anxious --scene 'music school' --cast Mia Leo `
  --text 'I broke a violin string minutes before my violin recital.' `
  --beats panic doubt courage relief `
  --shots `
    'Mia lifts a snapped violin string as the stage manager calls her name.' `
    'Leo opens his violin case and offers Mia his own violin.' `
    'Mia tests a scale on the borrowed violin and steps onto the stage.' `
    'Leo applauds from the wings as Mia finishes her last note.' `
  --seed 81 --out my_story.json
```

### Command options

| Option | What it controls | Default |
|---|---|---|
| `--text` | First-person premise from the first character's perspective | Required |
| `--scene` | Setting shared by all panels | Required |
| `--cast` | Two distinct names, in speaking order | Required |
| `--emotion` | Starting emotion from the six supported choices | Required |
| `--beats` | Four or five emotional beats; one per panel | Four beats based on emotion |
| `--shots` | Fixed visual actions for dialogue-only generation | Model writes actions |
| `--candidates` | Drafts per story or lines per shot, from 1 to 60 | `12` |
| `--seed` | Sampling seed | Random |
| `--out` | New JSON output path | `panel_runs/<seed>.json` |

For five panels, try `--beats panic doubt resolve courage relief`. Keep each input on one line and avoid the `|` character, which separates fields in the model's output.

## Example output

The first panel from the [storyboard demo](storyboard_demo.json) pairs a supplied visual with generated dialogue:

```json
{
  "panel": 1,
  "scene": "music school",
  "emotion_beat": "panic",
  "speaker": "Mia",
  "visual": "Mia lifts a snapped violin string as the stage manager calls her name.",
  "dialogue": "Why did I have to break that string?"
}
```

The full JSON also contains the premise, cast, emotion, beats, and generation metadata. Compare the [free draft](violin_demo.json) with the [guided draft](storyboard_demo.json) to see how supplying actions changes the result.

## Pipeline

```text
Premise + scene + two characters + emotion
                    ↓
        Choose four or five beats
                    ↓
      Qwen2.5 + StoryWeaver LoRA
                    ↓
       ┌────────────┴────────────┐
   Free generation          Storyboard mode
   Draft whole scripts      Keep supplied actions
   Filter and rank          Rank dialogue per shot
       └────────────┬────────────┘
                    ↓
           Panel-by-panel JSON
```

**Free generation** rejects malformed drafts, repeated actions or dialogue within a story, and high visual overlap with training stories or JSON files in `panel_runs/`. It then ranks the remaining drafts by shared words with the premise and scene, repetition, and overlap. These checks can miss paraphrased plots. Changing the history folder can change the selected draft even with the same seed.

**Storyboard mode** keeps each visual exactly as supplied. It chooses a dialogue line for the current shot and includes that line in the context for the next shot. It does not check your supplied visuals for originality.

## Project structure

```text
StoryWeaver/
├── generate_panels.py        # Local generator and command-line interface
├── panel_model.py            # Base model, tokenizer, prompts, and corpus loader
├── story_quality.py          # Text normalization and overlap checks
├── train_panels.py           # LoRA training and checkpoint selection
├── compare_panels.py         # Base vs. adapter comparison
├── panels_train.txt          # 18 training stories
├── panels_dev.txt            # 6 development stories
├── panel_adapter/            # Local weights and config (not in Git)
├── panel_runs/               # Generated stories and comparison history (not in Git)
├── panel_training.json       # Loss and perplexity by epoch
├── panel_comparison.json     # Raw outputs and formatting metrics
├── requirements-panels.txt   # Local model dependencies
├── DATASET.md                # Corpus format and split details
└── README.md
```

This tree focuses on the local model. The older `story_generation.py`, `batch_generate.py`, and `evaluate.py` scripts use a different story format. Use `generate_panels.py` and `compare_panels.py` for the adapter described here.

## Training and evaluation

The [synthetic corpus](DATASET.md) contains **24 stories and 101 panels** across six emotions. Training uses 18 stories; the other six guide checkpoint selection. Each record pairs a premise and cast with alternating lines of action and dialogue.

```powershell
# Train a new adapter. Back up any existing adapter and training report first.
& $py -X utf8 train_panels.py

# Compare the saved adapter with the base model. This replaces panel_comparison.json.
& $py -X utf8 compare_panels.py
```

If you already have an adapter, run only the comparison command. Training freezes the base weights and updates 540,672 LoRA parameters. The recorded run used six epochs and saved **epoch 4**, which had the lowest development loss.

| Metric on the same six development prompts | Base model | Adapter, epoch 4 |
|---|---:|---:|
| Answer-token loss (lower is better) | 2.7241 | 2.1805 |
| Perplexity (lower is better) | 15.24 | 8.85 |
| Panels matching the requested speaker, beat, and format | 0/24 | 24/24 |
| Complete scripts in the requested format | 0/6 | 6/6 |

**What these results mean:** The adapter followed the requested structure more consistently. The base model often wrote Markdown or prose instead. The comparison uses greedy decoding without the generator's ranking step. These six examples also selected the checkpoint, so this is not an independent test of story quality. Review dialogue, character consistency, and plot logic before using a draft.

Inspect the [training history](panel_training.json) and [raw comparison outputs](panel_comparison.json) to see the evidence behind the table.

## Troubleshooting

| Problem | What to check |
|---|---|
| Base model not found | Run the snapshot download in step 2 under the same user account. The loader only reads the local cache. |
| Adapter cannot load | Check that both files are directly inside `panel_adapter/`, not inside a second nested folder. |
| No acceptable draft | Use a more concrete premise, omit the seed, or increase `--candidates` to `24`. |
| Output already exists | Choose another `--out` path or omit the fixed seed. |
| CUDA runs out of memory during generation | Close other GPU-heavy applications and try `--candidates 2` to reduce the sampling batch size. |
