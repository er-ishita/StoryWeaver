#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
batch_generate.py — generate a MoodWeaver evaluation set with the BASE models
(llama = Qwen2.5 1.5B, mistral = Mistral 7B) by importing stage2_story_generation
and loading each model ONCE, then looping over many (emotion, panel-count) settings.

Why import instead of shelling out 30 times: each `python stage2_story_generation.py`
call reloads the whole model into the GPU. For Mistral 7B that meant 30 reloads and
the Windows access-violation crashes. Here the model is loaded a single time per run.

    python batch_generate.py                      # both llama + mistral, 30 each
    python batch_generate.py --models llama        # just Qwen 1.5B
    python batch_generate.py --models mistral --runs 30 --resume
    python batch_generate.py --panels 4 6 8 10 --runs 24

Output (default): eval_set_llama/  and  eval_set_mistral/
Files: story_<emotion>_p<panels>_<seq>.json  (schema identical to your generator,
with _meta.emotion / _meta.panel_count / _meta.model_used for evaluate.py).

Then evaluate (merged vs base):
    python evaluate.py --models "merged=eval_set" \
        "mistral=eval_set_mistral" "qwen=eval_set_llama" --judge --conditioning
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from itertools import cycle, product
from typing import Any, Dict, List, Optional, Tuple

# Make non-ASCII (curly quotes etc.) safe to print/log on Windows' cp1252 console.
for _s in (sys.stdout, sys.stderr):
    try:
        _s.reconfigure(encoding="utf-8")  # py3.7+
    except Exception:
        pass

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Per-emotion user context so prompts aren't incoherent (e.g. a "heavy" line for happy).
EMOTION_CONTEXT = {
    "sad":     "everything feels heavy lately, even small things",
    "angry":   "i said something i regret and i keep replaying it",
    "tired":   "can't get out of bed today, just empty and worn out",
    "happy":   "today was unexpectedly beautiful and i feel light",
    "anxious": "my mind won't stop racing and everything feels like a threat",
    "grief":   "the house is too quiet since they're gone",
}


def _envf(key: str, default: float) -> float:
    try:
        return float(os.environ.get(key, default))
    except Exception:
        return default


def build_plan(runs: int, emotions: List[str], panels: List[int]) -> List[Tuple[str, int]]:
    combos = list(product(emotions, panels))
    it = cycle(combos)
    return [next(it) for _ in range(runs)]


def generate_set(model_key: str, out_dir: str, runs: int,
                 emotions: List[str], panels: List[int],
                 device: str, resume: bool) -> Tuple[int, int, List[Tuple[str, str]]]:
    """Load one model, generate `runs` stories varying emotion/panels, save each."""
    # Heavy import happens here so the module can be imported/tested without torch.
    import stage2_story_generation as s2

    os.makedirs(out_dir, exist_ok=True)
    plan = build_plan(runs, emotions, panels)

    print(f"\n[{model_key}] loading model once "
          f"({s2.MODEL_REGISTRY[model_key]['display']}) ...", flush=True)
    t0 = time.time()
    gen = s2.StoryGenerator(model_key=model_key, device=device)
    print(f"[{model_key}] model ready in {round(time.time()-t0,1)}s\n", flush=True)

    temp = _envf("TEMPERATURE", 0.72)
    top_p = _envf("TOP_P", 0.92)
    rep = _envf("REPETITION_PENALTY", 1.15)
    conf = _envf("EMOTION_CONFIDENCE", 0.72)
    retries = int(_envf("RETRY_ATTEMPTS", 5))

    per_emotion: Dict[str, int] = {}
    ok, failed = 0, []
    for idx, (emotion, n) in enumerate(plan, start=1):
        per_emotion[emotion] = per_emotion.get(emotion, 0) + 1
        stem = f"story_{emotion}_p{n}_{per_emotion[emotion]:02d}"
        target = os.path.join(out_dir, f"{stem}.json")
        if resume and os.path.exists(target):
            print(f"[{model_key}][{idx:>2}/{len(plan)}] skip (exists) {stem}")
            ok += 1
            continue

        sec = s2.SECONDARY_DEFAULTS.get(emotion, [{"emotion": "unnamed", "score": 0.10}])
        emo = s2.EmotionOutput(
            primary_emotion=emotion, confidence=conf, secondary_emotions=sec,
            somatic_markers=True, user_text=EMOTION_CONTEXT.get(emotion, "..."),
        )
        print(f"[{model_key}][{idx:>2}/{len(plan)}] emotion={emotion:<8} panels={n} ...",
              end=" ", flush=True)
        try:
            script = gen.generate(
                emotion=emo, panel_count=n,
                temperature=temp, top_p=top_p, rep_penalty=rep, max_retries=retries,
            )
            payload = script.to_dict()
            payload["_meta"]["emotion"] = emotion
            payload["_meta"]["panel_count"] = n
            payload["_meta"]["arc"] = s2.MOOD_ARCS.get(emotion, s2.DEFAULT_ARC)["journey"]
            with open(target, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, ensure_ascii=False)
            ok += 1
            print(f"ok ({payload['_meta'].get('generation_time_s','?')}s) -> {stem}.json")
        except Exception as e:
            # Base models often fail the schema after retries — record and continue.
            msg = str(e).splitlines()[0][:160]
            failed.append((stem, msg))
            print(f"FAILED: {msg}")

    print(f"\n[{model_key}] saved {ok}/{len(plan)} -> {out_dir}/")
    for stem, why in failed:
        print(f"        - {stem}: {why}")
    return ok, len(plan), failed


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Batch-generate eval sets with base models.")
    ap.add_argument("--models", nargs="+", default=["llama", "mistral"],
                    choices=["llama", "mistral", "tiny", "finetuned"],
                    help="which registry models to run (default: llama mistral)")
    ap.add_argument("--runs", type=int, default=30, help="stories per model (default 30)")
    ap.add_argument("--emotions", nargs="+",
                    default=["sad", "angry", "tired", "happy", "anxious", "grief"])
    ap.add_argument("--panels", nargs="+", type=int, default=[4, 5, 6, 7, 8],
                    help="panel counts to cycle (4-10)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-prefix", default="eval_set_",
                    help="output folder prefix; folder = <prefix><model> (default eval_set_)")
    ap.add_argument("--resume", action="store_true", help="skip stories already saved")
    args = ap.parse_args(argv)

    if not os.path.exists("stage2_story_generation.py"):
        print("ERROR: stage2_story_generation.py must be in the current directory.",
              file=sys.stderr)
        return 2
    for n in args.panels:
        if not (4 <= n <= 10):
            print(f"ERROR: panel count {n} out of range 4-10.", file=sys.stderr)
            return 2

    summary = []
    for m in args.models:
        out_dir = f"{args.out_prefix}{m}"
        ok, total, failed = generate_set(m, out_dir, args.runs, args.emotions,
                                         args.panels, args.device, args.resume)
        summary.append((m, out_dir, ok, total, len(failed)))

    print("\n" + "=" * 60)
    print("SUMMARY")
    for m, out_dir, ok, total, nfail in summary:
        print(f"  {m:<9} -> {out_dir:<22} {ok}/{total} ok, {nfail} failed")
    print("=" * 60)
    def _lbl(m: str) -> str:
        return "qwen" if m == "llama" else m
    folders = " ".join(f'"{_lbl(m)}={o}"' for m, o, *_ in summary)
    print("Evaluate merged vs base:")
    print(f'  python evaluate.py --models "merged=eval_set" {folders} --judge --conditioning')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())