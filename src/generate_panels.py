import argparse
import json
import secrets
from functools import cache
from pathlib import Path

import torch
from peft import PeftModel

from .panel_model import ADAPTER, RUNS, corpus, load_base, prefix, prompt
from .story_quality import Novelty, content, words

ARCS = {
    'angry': ['anger', 'defense', 'resolve', 'respect'],
    'sad': ['disappointment', 'hesitation', 'choice', 'connection'],
    'grief': ['ache', 'memory', 'resolve', 'tenderness'],
    'tired': ['fatigue', 'concern', 'decision', 'relief'],
    'happy': ['anticipation', 'surprise', 'pride', 'joy'],
    'anxious': ['panic', 'doubt', 'courage', 'relief'],
}


def parse(text, item):
    lines = text.strip().splitlines()
    if len(lines) != len(item['beats']):
        return None
    panels = []
    for number, line in enumerate(lines):
        parts = [part.strip() for part in line.split('|')]
        if len(parts) != 4 or not line.startswith(prefix(item, number)):
            return None
        _, speaker, visual, dialogue = parts
        if len(words(visual)) < 5 or not words(dialogue):
            return None
        panels.append(dict(panel=number+1, scene=item['scene'], emotion_beat=item['beats'][number],
                           speaker=speaker, visual=visual, dialogue=dialogue))
    return panels


def rank(panels, item, index):
    scenes = [words(panel['visual']) for panel in panels]
    lines = [words(panel['dialogue']) for panel in panels]
    if len(set(scenes)) != len(scenes) or len(set(lines)) != len(lines):
        return None
    overlap, _ = index.compare(scenes)
    if overlap >= 0.5:
        return None
    ignored = set('first last before after never just have has had been about will would could want'.split())
    anchors = content(words(item['premise'] + ' ' + item['scene'])) - ignored
    tokens = sum(scenes + lines, ())
    hits = anchors.intersection(tokens)
    if anchors and not hits:
        return None
    pairs = list(zip(tokens, tokens[1:]))
    repetition = 1 - len(set(pairs)) / len(pairs)
    return len(hits) - 3 * repetition - overlap


def storyboard(model, tokenizer, item, candidates):
    history = prompt(tokenizer, item)
    panels = []
    scores = []
    for number, shot in enumerate(item['shots']):
        history += f'{prefix(item, number)} {shot} |'
        inputs = tokenizer(history, return_tensors='pt').to(model.device)
        options = {}
        for start in range(0, candidates, 6):
            output = model.generate(**inputs, do_sample=True, temperature=0.8, top_p=0.95,
                                    num_return_sequences=min(6, candidates-start), max_new_tokens=32,
                                    eos_token_id=[tokenizer.eos_token_id, tokenizer.encode('\n')[0]],
                                    pad_token_id=tokenizer.pad_token_id)
            for text in tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True):
                line = text.split('\n')[0].strip()
                tokens = words(line)
                if not 2 <= len(tokens) <= 22 or '|' in line or not line.endswith(('.', '!', '?')):
                    continue
                if any(words(panel['dialogue']) == tokens for panel in panels):
                    continue
                current = content(words(shot))
                stale = content(words(item['premise'])) - current
                shared = content(tokens) & current
                options[line] = (len(shared) - len(content(tokens) & stale)
                                 - abs(len(tokens)-7)/16 - (len(tokens)-len(set(tokens))) * 0.25)
        if not options:
            raise ValueError(f'No usable dialogue for shot {number+1}. Increase --candidates.')
        line = max(options, key=options.get)
        history += ' ' + line + '\n'
        scores.append(len(options))
        panels.append(dict(panel=number+1, scene=item['scene'], emotion_beat=item['beats'][number],
                           speaker=item['cast'][number % 2], visual=shot, dialogue=line))
    return dict(**item, panels=panels, _meta=dict(model='panel_adapter', mode='supplied shots',
                accepted_lines_per_shot=scores, panel_count=len(panels)))


@cache
def load_writer():
    base, tokenizer = load_base()
    return PeftModel.from_pretrained(base, ADAPTER).eval(), tokenizer


@torch.inference_mode()
def generate(item, seed, candidates, previous):
    model, tokenizer = load_writer()
    torch.manual_seed(seed)
    if item.get('shots'):
        result = storyboard(model, tokenizer, item, candidates)
        result['_meta'].update(seed=seed, candidates=candidates)
        return result
    index = Novelty()
    for number, sample in enumerate(corpus('train')):
        index.compare([words(scene) for scene in sample['visuals']], number)
    for path in previous:
        prior = json.loads(path.read_text(encoding='utf8'))
        index.compare([words(panel['visual']) for panel in prior['panels']], path.name)
    intro = prompt(tokenizer, item) + prefix(item, 0)
    inputs = tokenizer(intro, return_tensors='pt').to(model.device)
    accepted = []
    for start in range(0, candidates, 6):
        outputs = model.generate(**inputs, do_sample=True, temperature=0.78, top_p=0.93,
                                 repetition_penalty=1.09, max_new_tokens=60*len(item['beats']),
                                 num_return_sequences=min(6, candidates-start), pad_token_id=tokenizer.pad_token_id)
        for suffix in tokenizer.batch_decode(outputs[:, inputs.input_ids.shape[1]:], skip_special_tokens=True):
            panels = parse(prefix(item, 0) + suffix, item)
            if panels:
                score = rank(panels, item, index)
                if score is not None:
                    accepted.append((score, panels))
    if not accepted:
        raise ValueError('No grounded, correctly formatted draft. Try a more concrete premise or more candidates.')
    _, panels = max(accepted, key=lambda pair: pair[0])
    return dict(**item, panels=panels, _meta=dict(model='panel_adapter', seed=seed,
                candidates=candidates, accepted=len(accepted), panel_count=len(panels)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--text', required=True)
    parser.add_argument('--scene', required=True)
    parser.add_argument('--cast', nargs=2, required=True)
    parser.add_argument('--emotion', choices=ARCS, required=True)
    parser.add_argument('--beats', nargs='+')
    parser.add_argument('--shots', nargs='+', help='One quoted visual action per beat; generate dialogue only')
    parser.add_argument('--seed', type=int, default=secrets.randbits(32))
    parser.add_argument('--candidates', type=int, default=12)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    beats = args.beats or ARCS[args.emotion]
    if len(beats) not in (4, 5) or not 1 <= args.candidates <= 60:
        parser.error('Use four or five beats and 1-60 candidates.')
    if args.shots and len(args.shots) != len(beats):
        parser.error('Supply exactly one shot per beat.')
    fields = [args.text, args.scene, *args.cast, *beats, *(args.shots or [])]
    if len(set(name.casefold() for name in args.cast)) != 2 or any(
            not value.strip() or '|' in value or len(value.splitlines()) != 1 for value in fields):
        parser.error('Use distinct names and nonempty single-line fields without pipes.')
    item = dict(premise=args.text, scene=args.scene, cast=args.cast, emotion=args.emotion, beats=beats)
    if args.shots:
        item['shots'] = args.shots
    target = args.out or RUNS / f'{args.seed}.json'
    if target.exists():
        parser.error('Output already exists. Choose another file.')
    previous = RUNS.glob('*.json')
    result = generate(item, args.seed, args.candidates, previous)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf8')
    print(target, result['_meta'])
    for panel in result['panels']:
        print(panel['emotion_beat'], panel['visual'], panel['speaker'] + ':', panel['dialogue'])


if __name__ == '__main__':
    main()
