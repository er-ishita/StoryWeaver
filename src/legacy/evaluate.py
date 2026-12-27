import argparse
import json
from pathlib import Path
from statistics import mean

from ..story_quality import Novelty, load_corpus, read_story, validate, visuals, words


def evaluate(folder, corpus):
    history = Novelty()
    endings, motifs, errors, copies, lengths, reused = [], [], {}, [], [], []
    files = sorted(folder.glob('*.json'))
    if not files:
        raise ValueError(f'No JSON files in {folder}')
    for path in files:
        try:
            story = read_story(path)
            scenes = visuals(story)
            count = int(story['_meta']['panel_count'])
            issue = validate(story, count)
            if issue:
                errors[path.name] = issue
        except (ValueError, TypeError, KeyError) as error:
            errors[path.name] = str(error)
            continue
        lengths.extend(map(len, scenes))
        endings.append(scenes[-1])
        motif = str(story.get('recurring_motif', ''))
        motifs.append(words(motif))
        if history.repeated_motif(motif):
            reused.append(path.name)
        history.motifs.append(motif)
        for source, (score, match) in [('previous', history.compare(scenes, path.name)),
                                       ('dataset', corpus.compare(scenes))]:
            if score >= 0.5:
                copies.append([path.name, source, match, round(score, 3)])
    return dict(files=len(files), quality_pass=len(files)-len(errors), scored=len(endings),
                unique_endings=len(set(endings)), unique_motifs=len(set(motifs)),
                mean_visual_words=round(mean(lengths), 1) if lengths else None,
                flagged_stories=len({entry[0] for entry in copies}), recent_motif_reuse=len(reused),
                matches=copies, errors=errors)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', required=True, help='name=directory or directory')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    corpus = Novelty()
    load_corpus(corpus)
    results = {}
    for spec in args.models:
        label, _, directory = spec.partition('=')
        results[label] = evaluate(Path(directory or label), corpus)
        print(label, {key: value for key, value in results[label].items() if key not in ('matches', 'errors')})
    if args.out:
        args.out.write_text(json.dumps(results, indent=2), encoding='utf-8')
