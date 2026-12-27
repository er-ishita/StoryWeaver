# StoryWeaver

StoryWeaver turns a premise, a setting, and two characters into a **four- or five-panel comic script**. Each panel pairs a visible action with dialogue and an emotional beat. The output is editable JSON, not rendered artwork.

For example, give Mia a broken violin string minutes before a recital and ask for an arc of **panic → doubt → courage → relief**. StoryWeaver can draft both the action and the dialogue, or write dialogue for a storyboard you supply.

The local model uses **Qwen2.5-0.5B-Instruct** with a **LoRA adapter**. Once the model files are on disk, generation runs offline without an API key or `.env` file.

## Index

- [Features](#features)
- [Quick start](#quick-start)
- [Browser studio](#browser-studio)
- [How to run](#how-to-run)
- [Example output](#example-output)
- [Pipeline](#pipeline)
- [Project structure](#project-structure)
- [Training and evaluation](#training-and-evaluation)
- [Troubleshooting](#troubleshooting)

## Features

- **Browser studio:** Write a brief, preview your panels, reopen saved stories, copy the script, or export JSON. No Node.js or frontend build step is required.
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
& $py -c "from huggingface_hub import snapshot_download; from src.panel_model import BASE, REVISION; snapshot_download(BASE, revision=REVISION, allow_patterns=['*.json', '*.safetensors', 'merges.txt'])"
```

### 3. Get the StoryWeaver adapter

**The adapter weights are not included in Git.** You need both the base model and the adapter. Choose one route:

- **Use pretrained weights:** [Download the StoryWeaver adapter from Google Drive](https://drive.google.com/drive/folders/1bQt-cYGUCLD-9o8Sk2EBbQ863DFggSWT?usp=sharing). Place `adapter_model.safetensors` beside its matching configuration under `panel_adapter/`. Do not nest a second adapter folder inside it.
- **Train locally:** Run `& $py -m src.train_panels` using the included corpus. Training saves an adapter when a checkpoint improves on the base model.

```text
panel_adapter/
├── adapter_config.json
└── adapter_model.safetensors
```

## Browser studio

```powershell
& $py -X utf8 -m src.server
```

Open [StoryWeaver on localhost](http://127.0.0.1:8765) and keep the terminal open. The initial preview is an edited [sample](examples/guided_demo.json), not a live model prediction. Choose **New story** to clear the brief or **Surprise me** for a starting idea. Pick **Free story** to draft actions and dialogue, or **Storyboard** to supply one action per panel. Choose four or five panels and generate. The first request loads the model; subsequent requests reuse it.

**History** shows the latest 50 studio outputs stored locally as `panel_runs/studio-*.json`. These files contain your premise and dialogue. They are excluded from Git. **Copy** copies the script; **Export JSON** downloads the displayed story. Stop the server with `Ctrl+C`. For another port, use `-m src.server --port 8766` and open the address printed in the terminal.

## How to run

Prefer the command line? Run these commands from the same environment without starting the server.

### Generate a complete script

```powershell
& $py -X utf8 -m src.generate_panels `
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
& $py -X utf8 -m src.generate_panels `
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

The first panel from the [storyboard demo](examples/storyboard_demo.json) pairs a supplied visual with generated dialogue:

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

The full JSON also contains the premise, cast, emotion, beats, and generation metadata. Compare the [free draft](examples/violin_demo.json) with the [guided draft](examples/storyboard_demo.json) to see how supplying actions changes the result.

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
├── src/                      # Python package
│   ├── server.py             # Local HTTP server and generation API
│   ├── generate_panels.py    # Drafting, ranking, and CLI
│   ├── panel_model.py        # Model loading, prompts, and data access
│   ├── story_quality.py      # Text overlap checks
│   ├── train_panels.py       # LoRA fine-tuning
│   ├── compare_panels.py     # Base vs. adapter comparison
│   └── legacy/               # Earlier Gemini and dataset tools
├── frontend/                 # HTML, CSS, JavaScript, and cover illustration
├── data/                     # Training and development stories, older outlines
├── docs/                     # Pipeline and dataset notes
├── examples/                 # Sample JSON scripts
├── reports/                  # Training history and evaluation results
├── panel_adapter/            # Adapter config and downloaded weights
├── panel_runs/               # Private local outputs (ignored by Git)
├── requirements-panels.txt   # Local model and studio dependencies
├── requirements.txt          # Legacy Gemini dependencies
└── README.md
```

See the [pipeline walkthrough](docs/pipeline.md) for implementation details. Older scripts use a different schema; run them as modules, for example `python -m src.legacy.evaluate --help`.

## Training and evaluation

The [synthetic corpus](docs/DATASET.md) contains **24 stories and 101 panels** across six emotions. Training uses 18 stories; the other six guide checkpoint selection. Each record pairs a premise and cast with alternating lines of action and dialogue.

```powershell
# Train a new adapter. Back up any existing adapter and training report first.
& $py -X utf8 -m src.train_panels

# Compare the saved adapter with the base model. This replaces reports/panel_comparison.json.
& $py -X utf8 -m src.compare_panels
```

If you already have an adapter, run only the comparison command. Training freezes the base weights and updates 540,672 LoRA parameters. The recorded run used six epochs and saved **epoch 4**, which had the lowest development loss.

| Metric on the same six development prompts | Base model | Adapter, epoch 4 |
|---|---:|---:|
| Answer-token loss (lower is better) | 2.7241 | 2.1805 |
| Perplexity (lower is better) | 15.24 | 8.85 |
| Panels matching the requested speaker, beat, and format | 0/24 | 24/24 |
| Complete scripts in the requested format | 0/6 | 6/6 |

**What these results mean:** The adapter followed the requested structure more consistently. The base model often wrote Markdown or prose instead. The comparison uses greedy decoding without the generator's ranking step. These six examples also selected the checkpoint, so this is not an independent test of story quality. Review dialogue, character consistency, and plot logic before using a draft.

Inspect the [training history](reports/panel_training.json) and [raw comparison outputs](reports/panel_comparison.json) to see the evidence behind the table.

## Troubleshooting

| Problem | What to check |
|---|---|
| Base model not found | Run the snapshot download in step 2 under the same user account. The loader only reads the local cache. |
| Adapter cannot load | Check that both files are directly inside `panel_adapter/`, not inside a second nested folder. |
| No acceptable draft | Use a more concrete premise, omit the seed, or increase `--candidates` to `24`. |
| Output already exists | Choose another `--out` path or omit the fixed seed. |
| CUDA runs out of memory during generation | Close other GPU-heavy applications and try `--candidates 2` to reduce the sampling batch size. |
