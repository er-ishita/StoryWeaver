import json
from contextlib import nullcontext

import torch
from peft import PeftModel

from .panel_model import ADAPTER, ROOT, corpus, load_base, prefix, prompt
from .story_quality import Novelty, words


@torch.inference_mode()
def main():
    base, tokenizer = load_base()
    model = PeftModel.from_pretrained(base, ADAPTER).eval()
    tokenizer.padding_side = 'left'
    cases = list(corpus('dev'))
    inputs = tokenizer([prompt(tokenizer, item) for item in cases], padding=True, return_tensors='pt').to(model.device)
    report = {}
    for name in ('base', 'adapter'):
        with model.disable_adapter() if name == 'base' else nullcontext():
            output = model.generate(**inputs, do_sample=False, max_new_tokens=230,
                                    pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        valid, formatted, reused = 0, 0, 0
        index = Novelty()
        for row, item in enumerate(corpus('train')):
            index.compare([words(scene) for scene in item['visuals']], row)
        for text, item in zip(texts, cases):
            lines = text.strip().splitlines()
            scenes = []
            for number, line in enumerate(lines[:len(item['beats'])]):
                parts = line.split('|')
                if len(parts) == 4 and line.startswith(prefix(item, number)) and words(parts[2]) and words(parts[3]):
                    scenes.append(words(parts[2]))
            formatted += len(scenes)
            if len(lines) == len(scenes) == len(item['beats']):
                valid += 1
                reused += int(index.compare(scenes)[0] >= 0.5)
        report[name] = dict(correct_panels=formatted, complete_scripts=valid, total_scripts=len(cases),
                            total_panels=sum(len(item['beats']) for item in cases),
                            train_overlap_flags_among_complete=reused, raw_outputs=texts)
        print(name, formatted, valid, flush=True)
        (ROOT / 'reports' / 'panel_comparison.json').write_text(json.dumps(report, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
