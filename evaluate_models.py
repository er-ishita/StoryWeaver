#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_models.py — run six metrics across model output folders and print one table:

  Reference-free (computed per folder):
    * Rule-based validation   — structural pass rate (panel count + non-empty fields)
    * Hallucination detection — schema faithfulness: motif adherence (↑) and
                                forbidden-emotion "leak" rate (↓). Your generator is
                                told to NEVER name emotions and to repeat the motif in
                                every panel; violations are the hallucination signal.
    * Perplexity              — fluency under the MERGED model (↓; own-variant ranking)

  Reference-based (hyp vs the reference folder, aligned by filename):
    * ROUGE-L (F1, ↑)
    * METEOR  (↑)
    * BERTScore-F1 (↑)

Because there are no human references, the reference defaults to the merged eval_set:
the base-model columns measure how closely Mistral/Qwen track the merged model. The
reference folder itself shows "ref" for those three. Pass --ref to change it, or
--refs-human <folder> to score everyone against a true human reference set instead.

    python evaluate_models.py eval_set eval_set_llama eval_set_mistral
    python evaluate_models.py eval_set eval_set_llama eval_set_mistral --ref eval_set
    python evaluate_models.py eval_set eval_set_llama eval_set_mistral --no-perplexity

Requires evaluate.py beside this file. Metric libs (torch/transformers, rouge-score,
nltk, bert-score) load lazily; any missing one shows "—" instead of crashing.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as E  #

FORBIDDEN_EMOTION_WORDS = ["sad", "sadness", "angry", "anger", "tired",
                           "anxious", "anxiety", "grief", "happy", "happiness"]

# --------------------------------------------------------------------------- #
# Loading with filenames (needed to align hyp/ref pairs)                       #
# --------------------------------------------------------------------------- #
def load_folder_map(folder: str) -> Dict[str, Tuple[E.Story, Dict[str, Any]]]:
    out: Dict[str, Tuple[E.Story, Dict[str, Any]]] = {}
    for fp in sorted(glob.glob(os.path.join(folder, "*.json"))):
        name = os.path.basename(fp)
        if name.endswith("_hi.json"):
            continue
        try:
            data = json.load(open(fp, encoding="utf-8"))
        except Exception:
            continue
        out[name] = (E.normalise_story(data), data)
    return out


# --------------------------------------------------------------------------- #
# Hallucination detection (schema faithfulness)                                #
# --------------------------------------------------------------------------- #
def _panel_texts(raw: Dict[str, Any]) -> List[str]:
    texts = []
    for p in raw.get("panels", []):
        if isinstance(p, dict):
            texts.append(" ".join(str(p.get(k, "")) for k in ("visual", "dialogue", "motion")))
        elif isinstance(p, str):
            texts.append(p)
    return texts


_MOTIF_STOP = {"with", "that", "this", "small", "single", "some", "very", "onto",
               "from", "into", "then", "over", "under", "near", "kind", "sort",
               "thing", "something", "somebody", "precise", "word", "description"}


def _visual_texts(raw: Dict[str, Any]) -> List[str]:
    """Prefer the 'visual' field (where the motif is required); fall back to all text."""
    vis = []
    for p in raw.get("panels", []):
        if isinstance(p, dict):
            v = str(p.get("visual", "")).strip()
            vis.append(v if v else " ".join(str(p.get(k, "")) for k in ("dialogue", "motion")))
        elif isinstance(p, str):
            vis.append(p)
    return vis


def hallucination_metrics(folder_map: Dict[str, Tuple[E.Story, Dict[str, Any]]]) -> Dict[str, float]:
    motif_scores, leak_scores = [], []
    for _, (st, raw) in folder_map.items():
        panels = _panel_texts(raw)          # full text for emotion-leak
        visuals = _visual_texts(raw)        # visual field for motif
        if not panels:
            continue
        motif = str(raw.get("recurring_motif", "")).lower()
        # motif content words: length >= 3 (keeps mug/cup/rim), minus generic stopwords
        motif_words = [w for w in re.findall(r"\b\w{3,}\b", motif) if w not in _MOTIF_STOP]
        if motif_words and visuals:
            hit = sum(1 for pt in visuals
                      if any(w in pt.lower() for w in motif_words)) / len(visuals)
            motif_scores.append(hit)
        leak = sum(1 for pt in panels
                   if any(re.search(rf"\b{w}\b", pt.lower()) for w in FORBIDDEN_EMOTION_WORDS)) / len(panels)
        leak_scores.append(leak)
    return {
        "motif_adherence": round(sum(motif_scores) / len(motif_scores), 3) if motif_scores else None,
        "emotion_leak": round(sum(leak_scores) / len(leak_scores), 3) if leak_scores else None,
    }


# --------------------------------------------------------------------------- #
# Reference-based (aligned by filename)                                         #
# --------------------------------------------------------------------------- #
def ref_based_metrics(hyp_map, ref_map):

    keys = [k for k in hyp_map if k in ref_map]

    if not keys:
        return {
            "ROUGE-1": None,
            "ROUGE-2": None,
            "ROUGE-L": None,
            "METEOR": None,
            "BERTScore": None,
            "BLEU": None,
            "_aligned": 0,
        }

    hyps = [hyp_map[k][0].full_text for k in keys]
    refs = [ref_map[k][0].full_text for k in keys]

    rouge = E.rouge_scores(hyps, refs) or {}

    return {

        "ROUGE-1": rouge.get("rouge1"),

        "ROUGE-2": rouge.get("rouge2"),

        "ROUGE-L": rouge.get("rougeL"),

        "METEOR": E.meteor_scores(hyps, refs),

        "BERTScore": E.bertscore_f1(hyps, refs),

        "BLEU": E.corpus_bleu(hyps, refs),

        "_aligned": len(keys),

    }

# --------------------------------------------------------------------------- #
# Per-folder evaluation                                                         #
# --------------------------------------------------------------------------- #
def eval_folder(label: str, fmap, ref_map, is_ref: bool,
                do_ppl: bool, do_ref: bool) -> Dict[str, Any]:
    stories = [st for st, _ in fmap.values()]
    m = {}

    m["n_stories"] = len(stories)

    m["struct_pass"] = (
        E.rule_based_checks(stories)["structural_pass_rate"]
        if stories else None
    )

    m.update(hallucination_metrics(fmap))

    m["distinct3"] = E.distinct_n(stories, 3)

    m["self_bleu"] = E.self_bleu(stories)

    m["lexical_rep"] = E.lexical_repetition(stories)

    m["avg_length"] = E.mean_length(stories)

    cond = E.emotion_conditioning_accuracy(stories)

    m["conditioning"] = cond["accuracy"] if cond else None

    m["perplexity"] = (
        E.perplexity(stories, E.MODEL_PATH)
        if (do_ppl and stories)
        else None
    )

    if do_ref and not is_ref:

        m.update(ref_based_metrics(fmap, ref_map))

    else:

        m.update({

            "ROUGE-1": "ref" if is_ref else None,

            "ROUGE-2": "ref" if is_ref else None,

            "ROUGE-L": "ref" if is_ref else None,

            "METEOR": "ref" if is_ref else None,

            "BERTScore": "ref" if is_ref else None,

            "BLEU": "ref" if is_ref else None,

        })

    return m

# --------------------------------------------------------------------------- #
# Table                                                                         #
# --------------------------------------------------------------------------- #
ROWS = [
    ("n_stories", "Stories", 0),

    ("struct_pass", "Rule-based pass ↑", 1),

    ("motif_adherence", "Motif adherence ↑", 1),

    ("emotion_leak", "Emotion leak ↓", -1),

    ("distinct3", "Distinct-3 ↑", 1),

    ("self_bleu", "Self-BLEU ↓", -1),

    ("lexical_rep", "Lexical repetition ↓", -1),

    ("avg_length", "Avg words", 0),

    ("conditioning", "Condition accuracy ↑", 1),

    ("perplexity", "Perplexity ↓", -1),

    ("ROUGE-1", "ROUGE-1 ↑", 1),

    ("ROUGE-2", "ROUGE-2 ↑", 1),

    ("ROUGE-L", "ROUGE-L ↑", 1),

    ("METEOR", "METEOR ↑", 1),

    ("BERTScore", "BERTScore-F1 ↑", 1),

    ("BLEU", "Corpus BLEU ↑", 1),
]


def render(labels: List[str], metrics: Dict[str, Dict[str, Any]], ref_label: str) -> str:
    w = max(13, max(len(l) for l in labels) + 2)
    L = []
    L.append("=" * (20 + w * len(labels) + 9))
    L.append("MODEL EVALUATION  (Comprehensive)     reference = " + ref_label)
    L.append("=" * (20 + w * len(labels) + 9))
    L.append("  {:<19}".format("metric") + "".join(f"{l:>{w}}" for l in labels) + f"{'best':>9}")
    L.append("  " + "-" * (19 + w * len(labels) + 9))

    def cell(v):
        if v is None:
            return f"{'—':>{w}}"
        if isinstance(v, float):
            return f"{v:>{w}.3f}"
        return f"{v:>{w}}"

    for key, lab, direction in ROWS:
        vals = [metrics[l].get(key) for l in labels]
        nums = [(l, v) for l, v in zip(labels, vals) if isinstance(v, (int, float))]
        best = ""
        if direction in (1, -1) and len(nums) >= 2:
            best = (max if direction == 1 else min)(nums, key=lambda x: x[1])[0]
        L.append("  {:<19}".format(lab) + "".join(cell(v) for v in vals) + f"{best[:8]:>9}")

    L.append("=" * (20 + w * len(labels) + 9))
    L.append("  ROUGE-L / METEOR / BERTScore are vs the reference folder (aligned by")
    L.append("  filename); 'ref' marks the reference itself. Perplexity is under the merged")
    L.append("  model. Emotion-leak counts panels naming a forbidden emotion word (lower=better).")
    return "\n".join(L)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate model folders on 6 metrics.")
    ap.add_argument("folders", nargs="+", help="model output folders (first = default reference)")
    ap.add_argument("--ref", help="reference folder for ROUGE-L/METEOR/BERTScore (default: first folder)")
    ap.add_argument("--refs-human", help="score EVERY folder against this human reference folder instead")
    ap.add_argument("--no-perplexity", action="store_true")
    ap.add_argument("--json-out")
    args = ap.parse_args(argv)

    for d in args.folders:
        if not os.path.isdir(d):
            print(f"ERROR: not a folder: {d}", file=sys.stderr)
            return 2

    maps = {d: load_folder_map(d) for d in args.folders}
    labels = []
    for d in args.folders:
        lbl = next((st.model_used for st, _ in maps[d].values() if st.model_used),
                   os.path.basename(os.path.normpath(d)))
        lbl = str(lbl)
        # keep columns compact: prefer a short tag
        short = {"MoodWeaver Fine-tuned (merged)": "merged",
                 "Qwen2.5 1.5B (Llama slot)": "qwen-1.5B",
                 "Mistral 7B": "mistral-7B",
                 "Qwen 0.5B (CPU test)": "qwen-0.5B"}.get(lbl, lbl)
        labels.append(short[:14])

    human = args.refs_human
    if human and not os.path.isdir(human):
        print(f"ERROR: --refs-human not a folder: {human}", file=sys.stderr)
        return 2
    ref_dir = human or args.ref or args.folders[0]
    ref_map = load_folder_map(ref_dir) if os.path.isdir(ref_dir) else {}
    ref_label = os.path.basename(os.path.normpath(ref_dir)) + (" (human)" if human else "")

    metrics: Dict[str, Dict[str, Any]] = {}
    for d, lbl in zip(args.folders, labels):
        is_ref = (not human) and (os.path.normpath(d) == os.path.normpath(ref_dir))
        metrics[lbl] = eval_folder(lbl, maps[d], ref_map, is_ref,
                                   do_ppl=not args.no_perplexity, do_ref=True)

    print("\n" + render(labels, metrics, ref_label))
    if args.json_out:
        json.dump(metrics, open(args.json_out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"\n[write] {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())