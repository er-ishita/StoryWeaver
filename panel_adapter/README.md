---
base_model: Qwen/Qwen2.5-0.5B-Instruct
library_name: peft
---

# StoryWeaver panel dialogue v1

English LoRA adapter for two-speaker comic scripts. Requires the base checkpoint pinned in [the loader](../src/panel_model.py). Use [the local generation CLI](../README.md), not a standalone model loader.

Trained on [18 synthetic stories](../docs/DATASET.md), with six development examples. Epoch 4 had the lowest validation loss. [Raw comparisons](../reports/panel_comparison.json) show strong adherence to the four-panel line format, but errors in narrative logic and relevance. Edit before publication. See [training and evaluation](../docs/pipeline.md).
