#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_dataset.py — Phase 1 of the MoodWeaver pipeline.

Builds a RAW, structured dataset (CSV, one row per story) — NOT ChatML,
NOT prompt+completion pairs. Every row has plain columns:

    id, primary_emotion, confidence, secondary_emotions, somatic_markers,
    user_text, panel_count, arc_journey, recurring_motif, mood_journey,
    panels, source, model_used, created_utc

`secondary_emotions` and `panels` are stored as JSON strings (one cell each) —
open the CSV in pandas and json.loads() them, or use --format parquet to keep
native types.

The teacher is only used to WRITE STORIES. The exact training prompt
(system+user text) is intentionally NOT stored here — that's built later,
fresh, by format_prompts.py from story_generation.build_system_prompt/
build_user_prompt. That's the whole point of splitting these two phases:
edit the prompt template anytime without regenerating data.

Usage:
    python generate_dataset.py --per-combo 120                # ~6*7*120 = 5040 rows
    python generate_dataset.py --per-combo 120 --out moodweaver_dataset.csv
    python generate_dataset.py --backend local --local-model Qwen/Qwen2.5-7B-Instruct

Requires story_generation.py beside this file, and:
    pip install -r requirements.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass

from story_quality import Novelty, load_corpus, validate, visuals

COLUMNS = [
    "id", "primary_emotion", "confidence", "secondary_emotions", "somatic_markers",
    "user_text", "panel_count", "arc_journey", "recurring_motif", "mood_journey",
    "panels", "source", "model_used", "created_utc",
]


def gate(data, expected_panels, motif_min_frac=0.5):
    issue = validate(data, expected_panels, motif_min_frac)
    return (False, [issue], None) if issue else (True, [], data)


class RateLimited(Exception):
    def __init__(self, delay):
        self.delay = delay


class FatalConfig(Exception):
    pass


def list_models():
    from google import genai
    with genai.Client(api_key=os.environ['GEMINI_API_KEY']) as client:
        return [model.name.removeprefix('models/') for model in client.models.list()
                if 'generateContent' in (model.supported_actions or [])]


def gemini_generate(system, user, model_name):
    from google.genai.errors import APIError
    from story_generation import gemini
    try:
        return gemini(system, user, model_name)
    except APIError as error:
        if error.code in (429, 503):
            raise RateLimited(20) from error
        raise FatalConfig(f'Gemini returned HTTP {error.code}') from error


def extract_json(raw: str) -> Optional[Any]:
    if not raw:
        return None
    clean = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    clean = re.sub(r"\s*```$", "", clean).strip()
    s, e = clean.find("{"), clean.rfind("}")
    if s < 0 or e <= s:
        return None
    try:
        return json.loads(clean[s:e + 1])
    except Exception:
        return None


def make_local_generator(repo: str, four_bit: bool, max_new_tokens: int, device='auto'):
    import torch  # type: ignore
    from transformers import (AutoTokenizer, AutoModelForCausalLM,  # type: ignore
                              BitsAndBytesConfig)
    print(f"[local] loading teacher {repo} (4bit={four_bit}) ...", flush=True)
    tok = AutoTokenizer.from_pretrained(repo)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    qcfg = None
    if four_bit:
        qcfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                  bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(
        repo, quantization_config=qcfg, device_map=device,
        torch_dtype='auto')
    model.eval()
    print("[local] teacher ready.", flush=True)

    def gen(system: str, user: str, temperature=0.9, top_p=0.95, rep_penalty=1.1) -> Optional[str]:
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": user}]
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=True,
                                 temperature=temperature, top_p=top_p, repetition_penalty=rep_penalty,
                                 pad_token_id=tok.eos_token_id)
        return tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)

    return gen


# --------------------------------------------------------------------------- #
# CSV persistence (raw columns — resumable)                                   #
# --------------------------------------------------------------------------- #
def load_progress(path: str) -> Dict[str, int]:
    """Count accepted rows per (emotion, panel_count) combo already in the CSV."""
    from collections import defaultdict
    done: Dict[str, int] = defaultdict(int)
    if not os.path.exists(path):
        return done
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            e, p = row.get("primary_emotion"), row.get("panel_count")
            if e and p:
                done[f"{e}_p{p}"] += 1
    return done


def open_csv_writer(path: str):
    new_file = not os.path.exists(path) or os.path.getsize(path) == 0
    fh = open(path, "a", newline="", encoding="utf-8")
    writer = csv.DictWriter(fh, fieldnames=COLUMNS)
    if new_file:
        writer.writeheader()
        fh.flush()
    return fh, writer


def write_row(fh, writer, row: Dict[str, Any]) -> None:
    writer.writerow(row)
    fh.flush()
    try:
        os.fsync(fh.fileno())
    except Exception:
        pass


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 1: build MoodWeaver's RAW structured dataset (no baked prompts).")
    ap.add_argument("--emotions", nargs="+",
                    default=["sad", "angry", "tired", "happy", "anxious", "grief"])
    ap.add_argument("--panels", nargs="+", type=int, default=[4, 5, 6, 7, 8, 9, 10])
    ap.add_argument("--per-combo", type=int, default=120,
                    help="accepted rows per (emotion,panel) combo — default gives 6*7*120=5040 rows")
    ap.add_argument("--motif-min-frac", type=float, default=0.5)
    ap.add_argument("--max-tries", type=int, default=6, help="content attempts per accepted row")
    ap.add_argument("--backend", default="gemini", choices=["gemini", "local"])
    ap.add_argument("--local-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--four-bit", action="store_true")
    ap.add_argument("--local-max-tokens", type=int, default=1400)
    ap.add_argument('--model', default=os.getenv('GEMINI_MODEL', 'gemini-3.1-flash-lite'))
    ap.add_argument("--list-models", action="store_true")
    ap.add_argument("--out", default="moodweaver_dataset.csv")
    ap.add_argument('--include-seed', action='store_true', help='Include authored radio examples')
    ap.add_argument("--rate-retries", type=int, default=2)
    ap.add_argument("--sleep", type=float, default=1.0)
    args = ap.parse_args(argv)

    if args.list_models:
        names = list_models()
        print("Models your key can call for generateContent:")
        for n in names:
            print("  -", n)
        if not names:
            print("  (none returned — check GEMINI_API_KEY)")
        return 0

    if not os.path.exists("story_generation.py"):
        print("ERROR: story_generation.py must be beside this script.", file=sys.stderr)
        return 2
    import story_generation as s2  # your exact prompts + schema + arcs

    teacher_local = None
    if args.backend == "local":
        teacher_local = make_local_generator(args.local_model, args.four_bit, args.local_max_tokens)

    done = load_progress(args.out)
    already = sum(done.values())
    if already:
        print(f"[resume] found {already} rows already in {args.out}")

    index = Novelty()
    prompts = load_corpus(index)
    if os.path.exists(args.out) and os.path.getsize(args.out):
        with open(args.out, encoding='utf-8', newline='') as existing:
            reader = csv.DictReader(existing)
            if reader.fieldnames != COLUMNS:
                ap.error('Output must be a structured dataset, not the source CSV')
            for row in reader:
                index.remember(dict(panels=json.loads(row['panels']), recurring_motif=row['recurring_motif']), row['id'])
    fh, writer = open_csv_writer(args.out)
    if args.include_seed:
        for path in sorted(Path(__file__).with_name('examples').glob('radio_*.json')):
            example = json.loads(path.read_text(encoding='utf-8'))
            if path.stem in index.names or validate(example, 5):
                continue
            write_row(fh, writer, dict(id=path.stem, primary_emotion='anxious', confidence=1,
                      secondary_emotions='[]', somatic_markers=True, panel_count=5,
                      user_text='Ten minutes before my first live radio show, my cohost lost her voice.',
                      arc_journey=s2.ARCS['anxious'], recurring_motif=example['recurring_motif'],
                      mood_journey=example['mood_journey'], panels=json.dumps(example['panels']),
                      source='seed', model_used='authored', created_utc=datetime.now(timezone.utc).isoformat()))
            index.remember(example, path.stem)
            done['anxious_p5'] += 1

    def finish(reason: str) -> int:
        fh.close()
        total = sum(load_progress(args.out).values())
        print("\n" + "=" * 60)
        print(reason)
        print(f"  {args.out} now holds {total} rows.")
        remaining = [f"{e}_p{n}" for e in args.emotions for n in args.panels
                     if done.get(f"{e}_p{n}", 0) < args.per_combo]
        if remaining:
            print(f"  still incomplete ({len(remaining)}): {remaining[:8]}"
                  f"{' ...' if len(remaining) > 8 else ''}")
            print("  Re-run the SAME command to resume from here.")
        else:
            print("  All combos complete. Ready for Phase 2 (format_prompts.py).")
        print("=" * 60)
        return int(bool(remaining))

    for emotion in args.emotions:
        sec = []
        arc = s2.ARCS.get(emotion, 'Earn the emotional turn.')
        for n in args.panels:
            combo = f"{emotion}_p{n}"
            need = args.per_combo - done.get(combo, 0)
            if need <= 0:
                print(f"[{emotion:<8} p{n}] already complete ({done[combo]}/{args.per_combo}) — skip")
                continue
            tries = 0
            while done.get(combo, 0) < args.per_combo and tries < args.max_tries * need:
                tries += 1
                emo = s2.EmotionOutput(primary_emotion=emotion, confidence=0.72,
                                       secondary_emotions=sec, somatic_markers=True,
                                       user_text=random.choice(prompts[emotion]) if prompts[emotion]
                                       else f'An ordinary moment shaped by {emotion}')
                system = s2.build_system_prompt(n) + '\n' + s2.direction()
                user = s2.build_user_prompt(emo, n)

                raw = None
                if args.backend == "local":
                    try:
                        raw = teacher_local(system, user)
                    except Exception as e:
                        print(f"[{emotion:<8} p{n}] local gen error: {str(e)[:100]}")
                        raw = None
                else:
                    rate_hits = 0
                    while True:
                        try:
                            raw = gemini_generate(system, user, args.model)
                            break
                        except FatalConfig as fc:
                            print(f"\n[FATAL] {fc}", file=sys.stderr)
                            avail = list_models()
                            if avail:
                                print("Available models for your key: " + ", ".join(avail), file=sys.stderr)
                                print(f"Re-run with e.g. --model {avail[0]}", file=sys.stderr)
                            return finish("Stopped on a configuration error (no requests wasted).")
                        except RateLimited as rl:
                            rate_hits += 1
                            if rate_hits > args.rate_retries:
                                return finish("Daily quota reached — progress saved, resume tomorrow.")
                            wait = min(rl.delay, 30.0)
                            print(f"[{emotion:<8} p{n}] rate limited; waiting {wait:.0f}s "
                                  f"({rate_hits}/{args.rate_retries})")
                            time.sleep(wait)

                data = extract_json(raw or "")
                ok, reasons, repaired = gate(data, n, args.motif_min_frac)
                if ok and (index.compare(visuals(data))[0] >= 0.5 or index.repeated_motif(data['recurring_motif'])):
                    ok, reasons = False, ['repeated story or motif']
                if ok:
                    row_id = uuid.uuid4().hex[:12]
                    index.remember(data, row_id)
                    write_row(fh, writer, {
                        "id": row_id,
                        "primary_emotion": emotion,
                        "confidence": 0.72,
                        "secondary_emotions": json.dumps(sec, ensure_ascii=False),
                        "somatic_markers": True,
                        "user_text": emo.user_text,
                        "panel_count": n,
                        "arc_journey": arc,
                        "recurring_motif": repaired["recurring_motif"],
                        "mood_journey": repaired["mood_journey"],
                        "panels": json.dumps(repaired["panels"], ensure_ascii=False),
                        "source": args.backend,
                        "model_used": args.model if args.backend == "gemini" else args.local_model,
                        "created_utc": datetime.now(timezone.utc).isoformat(),
                    })
                    done[combo] = done.get(combo, 0) + 1
                    print(f"[{emotion:<8} p{n}] accepted {done[combo]}/{args.per_combo} "
                          f"(try {tries}) — saved")
                else:
                    print(f"[{emotion:<8} p{n}] reject (try {tries}): {reasons[:3]}")
                time.sleep(args.sleep)

    return finish("Done.")


if __name__ == "__main__":
    raise SystemExit(main())
