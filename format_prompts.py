#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
format_prompts.py — Phase 2 of the MoodWeaver pipeline.

Reads the RAW dataset built by generate_dataset.py (plain columns, no baked
prompts) and turns every row into a ChatML {"messages": [...]} training
record by calling story_generation.build_system_prompt() /
build_user_prompt() FRESH, right now. That's the entire reason phase 1 and
phase 2 are separate scripts: edit the prompt template, rerun this file only
— no need to burn teacher-model calls again.

Output is one JSON object per line:
    {"messages": [{"role":"system",...}, {"role":"user",...}, {"role":"assistant",...}],
     "meta": {"id": ..., "emotion": ..., "panels": ..., "source": ...}}

Use --val-split 0.1 to reserve a prompt-disjoint validation split.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def build_record(row, s2):
    n = int(row["panel_count"])

    structured = 'panels' in row
    emotion = row['primary_emotion'] if structured else row['emotion']
    text = row['user_text'] if structured else row['user_prompt']
    if not text.strip() or not 4 <= n <= 10:
        return None
    if structured:
        target = dict(recurring_motif=row['recurring_motif'], mood_journey=row['mood_journey'],
                      panels=json.loads(row['panels']))
        if s2.validate(target, n):
            return None
        system = s2.build_system_prompt(n)
    else:
        panels = [(row.get(f'panel_{number}') or '').strip() for number in range(1, n+1)]
        if not all(panels) or len(set(panels)) != n:
            return None
        target = dict(recurring_motif=row['motif'], mood_journey=row['journey'], panels=panels)
        system = (f'Outline a comic with exactly {n} panels. Return JSON with recurring_motif, '
                  'mood_journey and panels (an array of short visual strings).')
    user = s2.build_user_prompt(s2.EmotionOutput(emotion, text), n)
    return dict(messages=[dict(role='system', content=system), dict(role='user', content=user),
                          dict(role='assistant', content=json.dumps(target, ensure_ascii=False))],
                meta=dict(id=row['id'], emotion=emotion, panels=n, source=row.get('source', 'outline')))

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Phase 2: build ChatML training JSONL from the raw dataset.")
    ap.add_argument("--dataset", default="moodweaver_dataset.csv")
    ap.add_argument("--out", default="moodweaver_train.jsonl")
    ap.add_argument("--val-split", type=float, default=0.0,
                    help="fraction of rows held out to a matching *_val.jsonl file (0 = no split)")
    ap.add_argument("--seed", type=int, default=42, help="shuffle seed for the val split")
    args = ap.parse_args(argv)

    if not os.path.exists("story_generation.py"):
        print("ERROR: story_generation.py must be beside this script.", file=sys.stderr)
        return 2
    import story_generation as s2

    if not os.path.exists(args.dataset):
        print(f"ERROR: dataset not found: {args.dataset}", file=sys.stderr)
        return 2

    with open(args.dataset, newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    from story_quality import Novelty, words
    index = Novelty()
    records, groups = [], {}
    for row in rows:
        try:
            record = build_record(row, s2)
        except (ValueError, TypeError, KeyError):
            continue
        if not record:
            continue
        prompt = words(row.get('user_text') or row.get('user_prompt'))
        panels = json.loads(record['messages'][-1]['content'])['panels']
        scenes = [words(panel if isinstance(panel, str) else panel['visual']) for panel in panels]
        if index.compare(scenes)[0] >= 0.5:
            continue
        index.compare(scenes, row['id'])
        groups.setdefault(prompt, []).append(record)
        records.append(record)
    print(f'Kept {len(records)}/{len(rows)} after validation and deduplication')
    if not records or not 0 <= args.val_split < 1 or (args.val_split and len(groups) < 2):
        ap.error('Need usable rows and a validation fraction in [0, 1) leaving training data')

    if args.val_split > 0:
        import random
        batches = list(groups.values())
        random.Random(args.seed).shuffle(batches)
        n_val = max(1, int(len(batches) * args.val_split))
        val = [record for group in batches[:n_val] for record in group]
        train = [record for group in batches[n_val:] for record in group]
        val_path = args.out.rsplit(".", 1)[0] + "_val.jsonl"
        with open(val_path, "w", encoding="utf-8") as f:
            for r in val:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with open(args.out, "w", encoding="utf-8") as f:
            for r in train:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(train)} train rows -> {args.out}")
        print(f"Wrote {len(val)} val rows   -> {val_path}")
    else:
        with open(args.out, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"Wrote {len(records)} rows -> {args.out}")


    return 0


if __name__ == "__main__":
    raise SystemExit(main())
