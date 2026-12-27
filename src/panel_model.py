import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = 'Qwen/Qwen2.5-0.5B-Instruct'
REVISION = '7ae557604adf67be50417f59c2c2f167def9a775'
ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / 'panel_runs'
ADAPTER = ROOT / 'panel_adapter'


def corpus(split):
    for block in (ROOT / 'data' / f'panels_{split}.txt').read_text(encoding='utf8').strip().split('\n\n'):
        header, *lines = block.splitlines()
        emotion, scene, first, second, premise = header.split('|')
        beats, visuals, dialogue = zip(*(line.split('|') for line in lines))
        yield dict(emotion=emotion, scene=scene, cast=[first, second], premise=premise,
                   beats=list(beats), visuals=visuals, dialogue=dialogue)


def prefix(item, index):
    return f"{index+1}. {item['beats'][index]} | {item['cast'][index % 2]} |"


def prompt(tokenizer, item):
    system = ('Write a short comic. Each line: number. emotion | speaker | visible action | dialogue. '
              'Alternate the two speakers. Use concrete details, a choice and a payoff. No commentary.')
    user = (f"Scene: {item['scene']}. Cast: {', '.join(item['cast'])}. "
            f"{item['cast'][0]} ({item['emotion']}): {item['premise']}\n"
            f"{len(item['beats'])} panels: " + ' -> '.join(item['beats']))
    return tokenizer.apply_chat_template([dict(role='system', content=system), dict(role='user', content=user)],
                                         tokenize=False, add_generation_prompt=True)


def load_base():
    options = dict(revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(BASE, **options)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.bfloat16 if device == 'cuda' and torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(BASE, torch_dtype=dtype, **options).to(device)
    return model, tokenizer
