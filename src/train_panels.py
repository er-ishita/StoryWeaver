import json
import math
import random

import torch
from peft import LoraConfig, get_peft_model

from .panel_model import ADAPTER, BASE, REVISION, ROOT, corpus, load_base, prefix, prompt


def encode(tokenizer, item, device):
    question = tokenizer.encode(prompt(tokenizer, item), add_special_tokens=False)
    lines = [f'{prefix(item, index)} {visual} | {line}' for index, (visual, line)
             in enumerate(zip(item['visuals'], item['dialogue']))]
    answer = tokenizer.encode('\n'.join(lines), add_special_tokens=False) + [tokenizer.eos_token_id]
    ids = torch.tensor([question + answer], device=device)
    labels = ids.clone()
    labels[:, :len(question)] = -100
    return dict(input_ids=ids, labels=labels), len(answer)


@torch.no_grad()
def evaluate(model, rows):
    model.eval()
    total = sum(model(**batch, use_cache=False).loss.item() * size for batch, size in rows)
    return total / sum(size for _, size in rows)


def main():
    torch.manual_seed(42)
    rng = random.Random(42)
    base, tokenizer = load_base()
    train, dev = list(corpus('train')), list(corpus('dev'))
    assert not {item['premise'] for item in train} & {item['premise'] for item in dev}
    train, dev = [[encode(tokenizer, item, base.device) for item in split] for split in (train, dev)]
    config = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=['q_proj', 'v_proj'],
                        task_type='CAUSAL_LM', bias='none')
    model = get_peft_model(base, config)
    model.print_trainable_parameters()
    optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=0.00025)
    best = evaluate(model, dev)
    report = dict(base=BASE, revision=REVISION, train=len(train), dev=len(dev), seed=42,
                  base_loss=best, base_perplexity=math.exp(best), epochs=[])
    print('Base validation loss:', best, flush=True)
    for epoch in range(1, 7):
        model.train()
        rng.shuffle(train)
        losses = []
        for step, (batch, _) in enumerate(train, 1):
            loss = model(**batch, use_cache=False).loss
            (loss / 2).backward()
            losses.append(loss.item())
            if step % 2 == 0 or step == len(train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        current = evaluate(model, dev)
        stats = dict(epoch=epoch, train_loss=sum(losses)/len(losses), dev_loss=current,
                     dev_perplexity=math.exp(current))
        report['epochs'].append(stats)
        print(stats, flush=True)
        if current < best:
            best = current
            report['best_epoch'] = epoch
            model.save_pretrained(ADAPTER, save_embedding_layers=False)
        if torch.cuda.is_available():
            report['peak_allocated_mib'] = round(torch.cuda.max_memory_allocated()/2**20)
        (ROOT / 'reports' / 'panel_training.json').write_text(json.dumps(report, indent=2), encoding='utf8')
    if 'best_epoch' not in report:
        raise RuntimeError('No improvement over baseline')


if __name__ == '__main__':
    main()
