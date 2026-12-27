import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


def words(text):
    return tuple(re.findall(r'\w+', text.casefold()))


def visuals(story):
    return [words(panel['visual']) for panel in story['panels']]


STOP = set('a an the of with on in and to at into for it by her his their he she they is as from '
           'while out over up off through down this that then across its around one now back'.split())


def content(tokens):
    return {token for token in tokens if len(token) > 2 and token not in STOP}


def validate(story, count, motif_fraction=0.5):
    if not isinstance(story, dict) or not isinstance(story.get('panels'), list):
        return 'Expected an object with a panels array'
    panels = story['panels']
    if len(panels) != count or not 4 <= count <= 10:
        return f'Expected exactly {count} panels (4-10)'
    for field in ('recurring_motif', 'mood_journey'):
        if not isinstance(story.get(field), str) or not words(story[field]):
            return f'Missing {field}'
    motif = set(words(story['recurring_motif'])) - set('a an the of with on in and to'.split())
    motions, beats, scenes = set(), set(), set()
    hits = 0
    for index, panel in enumerate(panels, 1):
        if not isinstance(panel, dict) or panel.get('panel') != index:
            return f'Number panels consecutively from 1; check panel {index}'
        for field in ('visual', 'motion', 'emotion_beat', 'dialogue'):
            if not isinstance(panel.get(field), str) or not panel[field].strip():
                return f'Panel {index} needs a nonempty {field} string'
        scene = words(panel['visual'])
        motion = words(panel['motion'])
        if len(scene) < 7 or len(motion) < 2:
            return f'Panel {index} needs a concrete scene and a physical action'
        if scene in scenes or motion in motions:
            return 'Each panel needs a different scene and action'
        scenes.add(scene)
        motions.add(motion)
        beats.add(words(panel['emotion_beat']))
        hits += bool(motif.intersection(scene))
    if hits < count * motif_fraction:
        return 'Name the motif in at least half of the visuals'
    if len(beats) < 3:
        return 'Show at least three distinct emotional beats'
    return None


class Novelty:
    def __init__(self):
        self.index = defaultdict(list)
        self.sizes = []
        self.names = []
        self.motifs = []

    def compare(self, scenes, add_as=None):
        tokens = sum(scenes, ())
        grams = set(zip(tokens, tokens[1:], tokens[2:]))
        panels = set(scenes)
        best, match = 0.0, None
        vocabulary = content(tokens)
        for kind, features in enumerate((grams, panels, vocabulary)):
            counts = Counter()
            for feature in features:
                counts.update(self.index.get((kind, feature), ()))
            for row, common in counts.items():
                score = 2 * common / (len(features) + self.sizes[row][kind])
                if score > best:
                    best, match = score, self.names[row]
            if add_as is not None:
                for feature in features:
                    self.index[kind, feature].append(len(self.names))
        if add_as is not None:
            self.names.append(add_as)
            self.sizes.append((len(grams), len(panels), len(vocabulary)))
        return best, match

    def remember(self, story, name):
        self.motifs.append(story['recurring_motif'])
        self.compare(visuals(story), name)

    def repeated_motif(self, motif):
        keys = content(words(motif))
        for previous in self.motifs[-12:]:
            other = content(words(previous))
            if keys and 2 * len(keys & other) >= 0.5 * (len(keys) + len(other)):
                return True
        return False


def load_corpus(index, path=Path(__file__).resolve().parents[1] / 'data' / 'dataset.csv'):
    prompts = defaultdict(list)
    if path.exists():
        with path.open(encoding='utf-8-sig', newline='') as source:
            for row in csv.DictReader(source):
                prompts[row['emotion']].append(row['user_prompt'])
                scenes = [words(row[f'panel_{number}']) for number in range(1, 7)
                          if row.get(f'panel_{number}')]
                if scenes:
                    index.compare(scenes, row['id'])
    return prompts


def read_story(path):
    story = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(story, dict) or not isinstance(story.get('panels'), list) or not story['panels']:
        raise ValueError('Missing panels')
    if not all(isinstance(panel, dict) and isinstance(panel.get('visual'), str)
               and words(panel['visual']) for panel in story['panels']):
        raise ValueError('Invalid visuals')
    return story
