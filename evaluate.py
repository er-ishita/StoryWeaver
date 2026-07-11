#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate.py — MoodWeaver story-generation evaluation + paper benchmarking.

Evaluates MoodWeaver's emotion-driven, panel-structured stories and places the
results next to two reference papers:


All heavy dependencies are imported lazily so that `python evaluate.py` (basic mode)
runs without torch/transformers installed.

CLI (backwards compatible with the documented interface):
  python evaluate.py                          # rule-based + hallucination
  python evaluate.py --perplexity             # + perplexity (loads merged model)
  python evaluate.py --nlp --refs r1.json     # + ROUGE / BERTScore vs references
  python evaluate.py --all  --refs r1.json    # everything above
  python evaluate.py --compare a.json b.json --all
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ----------------------------------------------------------------------------- #
# Optional .env loading (mirrors story_gen.py)                                   #
# ----------------------------------------------------------------------------- #
try:
    from dotenv import load_dotenv  # type: ignore

    load_dotenv()
except Exception:
    pass


def _env(key: str, default: Optional[str] = None) -> Optional[str]:
    val = os.environ.get(key, default)
    return val


MODEL_PATH = _env("MODEL_PATH", "moodweaver_stage2_merged")
OUTPUT_FILE = _env("OUTPUT_FILE", "story_dynamic.json")
TRANSLATED_OUTPUT_FILE = _env("TRANSLATED_OUTPUT_FILE", "story_dynamic_hi.json")
LLM_PROVIDER = _env("LLM_PROVIDER", "gemini")
GEMINI_API_KEY = _env("GEMINI_API_KEY")
EMOTIONS = ["sad", "angry", "tired", "happy", "anxious", "grief"]


# =============================================================================== #
# 1. PUBLISHED REFERENCE NUMBERS                                                  #
#    Hand-transcribed from the two papers so the benchmark table can sit your     #
#    scores next to theirs. Values you should re-verify against the PDF before     #
#    putting them in a paper are marked verify=True.                              #
# =============================================================================== #

PAPER_BENCHMARKS: Dict[str, Dict[str, Any]] = {
    "fan2018": {
        "title": "Hierarchical Neural Story Generation (Fan et al., ACL 2018)",
        "dataset": "WritingPrompts (300K prompt/story pairs)",
        "task": "prompt -> story (free-form, ~150 words for human eval)",
        # EXACT values transcribed from the paper (arXiv 1805.04833).
        "automatic": {
            # Table 3: perplexity on WritingPrompts (valid / test). Lower is better.
            "perplexity_ladder_test": {
                "GCNN_LM": 54.79,
                "GCNN+selfattn_LM": 51.18,
                "LSTM_seq2seq": 46.79,
                "Conv_seq2seq": 45.54,
                "Conv_seq2seq+selfattn": 37.94,
                "Ensemble": 36.93,
                "Fusion_best": 36.56,           # valid 36.08
                "lower_is_better": True,
            },
            "prompt_lm_val_perplexity": 63.06,  # the premise-generation LM
            # Prompt-ranking: 1 true + 9 random prompts; chance = 10%; over 1000 test
            # stories; fusion model highest (exact % is in their Figure 6, not a table).
            "prompt_ranking_chance": 10.0,
        },
        "human": {
            # Table 4: blind preference, hierarchical vs non-hierarchical LM.
            "preference_hierarchical_pct": 67.32,
            "preference_nonhier_pct": 32.68,
        },
        "notes": (
            "Argues BLEU/ROUGE are not useful for open-ended generation. "
            "Key automatic signals: perplexity (fluency) and prompt-ranking accuracy "
            "(story's dependence on its conditioning input)."
        ),
    },
    "xie2023": {
        "title": "The Next Chapter: LLMs in Storytelling (Xie et al., INLG 2023)",
        "dataset": "ROCStories / WritingPrompts / CNN News",
        "task": "conditional story generation; best system = GPT-3 (text-davinci-001, 175B)",
        # Reference-based (Table 2) and reference-free (Table 3), WritingPrompts split
        # -- the split closest to general open-domain story generation.
        "automatic_WP": {
            "GPT-3":  {"CBL": 28.6, "MSJ": 12.3, "BES": 81.6, "BRT": 11.7, "BBL": 24.4,
                       "SBL": 37.5, "D3": 69.6, "LRn": 9.7, "BAS": 4.3, "LEN": 120.6},
            "PROGEN": {"CBL": 32.3, "MSJ": 16.4, "BES": 81.4, "BRT": 13.3, "BBL": 27.6,
                       "SBL": 35.2, "D3": 35.2, "LRn": 2.6, "BAS": 5.4, "LEN": 136.9},
            "HINT":   {"CBL": 45.5, "MSJ": 12.8, "BES": 80.8, "BRT": 12.1, "BBL": 23.7,
                       "SBL": 64.1, "D3": 33.9, "LRn": 67.4, "BAS": 4.1, "LEN": 119.0},
            "BART":   {"CBL": 32.6, "MSJ": 16.2, "BES": 81.4, "BRT": 13.0, "BBL": 27.2,
                       "SBL": 35.3, "D3": 77.5, "LRn": 1.6, "BAS": 5.4, "LEN": 129.2},
            "human":  {"CBL": None, "MSJ": None, "BES": None, "BRT": None, "BBL": None,
                       "SBL": 27.1, "D3": 83.7, "LRn": 1.5, "BAS": 5.7, "LEN": 150.0},
        },
        # 5-aspect human evaluation, 1-5 scale. GPT-3 was top / near-human across
        # aspects. Exact per-aspect means are in the paper's Table 4 -- fill these in
        # from the PDF for a publication-grade table; left None so nothing is fabricated.
        "human_aspects": ["fluency", "coherence", "relatedness", "interestingness", "logicality"],
        "human_scale": "1-5 (higher better)",
        "human_GPT3": {"fluency": None, "coherence": None, "relatedness": None,
                       "interestingness": None, "logicality": None},
        "metric_glossary": {
            "CBL": "Corpus BLEU-4 vs human refs (quality; ↑)",
            "MSJ": "MS-Jaccard 4-gram overlap (quality; ↑)",
            "BES": "BERTScore F1 (semantic; ↑)",
            "BRT": "BLEURT, negated in their table (↓ as printed)",
            "BBL": "Backward-BLEU (diversity/recall; ↑)",
            "SBL": "Self-BLEU (inter-story diversity; ↓ better)",
            "D3":  "Distinct-3 (intra-story diversity; ↑)",
            "LRn": "Lexical Repetition of n-grams (↓ better)",
            "BAS": "BARTScore relatedness to condition (↓ better as printed; biased to machine text)",
            "LEN": "mean story length in words",
        },
        "notes": (
            "Finding: lexical metrics (BLEU/MSJ) correlate weakly with humans; "
            "model-based metrics (BERTScore/BLEURT/BARTScore) align better. "
            "Human evaluation is the gold standard."
        ),
    },
}


# =============================================================================== #
# 2. STORY LOADING / NORMALISATION                                                #
# =============================================================================== #

@dataclass
class Story:
    """Normalised view of a MoodWeaver story regardless of exact JSON shape."""
    raw: Dict[str, Any]
    emotion: Optional[str] = None
    panels: List[str] = field(default_factory=list)
    model_used: Optional[str] = None
    framing: List[str] = field(default_factory=list)
    intended_panels: Optional[int] = None

    @property
    def full_text(self) -> str:
        return "\n\n".join(p for p in (self.framing + self.panels) if p)

    @property
    def words(self) -> List[str]:
        return re.findall(r"\b\w+\b", self.full_text.lower())


def _extract_panel_text(panel: Any) -> str:
    """A panel may be a string or a dict with scene/dialogue/description fields."""
    if isinstance(panel, str):
        return panel.strip()
    if isinstance(panel, dict):
        parts: List[str] = []
        for key in ("scene", "scene_description", "description", "narration",
                    "visual", "motion", "text", "content", "dialogue",
                    "dialogues", "caption"):
            v = panel.get(key)
            if isinstance(v, str):
                parts.append(v)
            elif isinstance(v, list):
                parts.extend(str(x) for x in v if x)
        return " ".join(p.strip() for p in parts if p).strip()
    return str(panel).strip()


def normalise_story(obj: Dict[str, Any]) -> Story:
    """Best-effort normaliser. Handles a few plausible MoodWeaver JSON shapes."""
    meta = obj.get("_meta", {}) or {}
    emotion = (obj.get("emotion") or obj.get("EMOTION") or obj.get("mood")
               or meta.get("emotion") or (obj.get("config", {}) or {}).get("emotion"))
    panels_raw = (obj.get("panels") or obj.get("story") or obj.get("scenes")
                  or obj.get("output") or [])
    if isinstance(panels_raw, dict):
        panels_raw = list(panels_raw.values())
    if isinstance(panels_raw, str):
        panels_raw = [panels_raw]
    panels = [t for t in (_extract_panel_text(p) for p in panels_raw) if t]
    framing: List[str] = []
    for f in ("recurring_motif", "mood_journey"):
        v = obj.get(f)
        if isinstance(v, str) and v.strip() and v.strip() != "...":
            framing.append(v.strip())
    if not panels:
        for key in ("text", "content", "full_text"):
            if isinstance(obj.get(key), str):
                panels = [obj[key]]
                break
    s = Story(raw=obj, emotion=(emotion.lower() if isinstance(emotion, str) else None),
              panels=panels)
    s.framing = framing
    s.model_used = meta.get("model_used") or obj.get("model_used")
    ip = meta.get("panel_count") or obj.get("panel_count")
    try:
        s.intended_panels = int(ip) if ip is not None else None
    except Exception:
        s.intended_panels = None
    return s


def load_stories(path: str) -> List[Story]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Story file not found: {path}")
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if isinstance(data, dict):
        # single story, or {"stories":[...]}
        if "stories" in data and isinstance(data["stories"], list):
            return [normalise_story(s) for s in data["stories"]]
        return [normalise_story(data)]
    if isinstance(data, list):
        return [normalise_story(s) for s in data]
    raise ValueError(f"Unrecognised JSON structure in {path}")


# Recover an emotion label from the filename, e.g. story_sad.json -> "sad".
def _emotion_from_filename(path: str) -> Optional[str]:
    stem = os.path.splitext(os.path.basename(path))[0].lower()
    for e in EMOTIONS:
        if e in stem:
            return e
    return None


def load_many(spec: str) -> List[Story]:
    """Load stories from a single file, a directory of JSONs, or a glob pattern.

    This is what lets the benchmark AVERAGE over many stories. Generate one story
    per emotion (or many runs) and point --input at the folder / glob, e.g.:
        python evaluate.py --papers --input "eval_set/*.json" --conditioning
    Emotion labels are filled (in priority order) from the JSON field, the
    filename (story_sad.json -> sad), then the .env EMOTION as a last resort.
    """
    import glob as _glob

    paths: List[str] = []
    if os.path.isdir(spec):
        paths = sorted(_glob.glob(os.path.join(spec, "*.json")))
    elif any(ch in spec for ch in "*?["):
        paths = sorted(_glob.glob(spec))
    else:
        paths = [spec]
    if not paths:
        raise FileNotFoundError(f"No story files matched: {spec}")

    out: List[Story] = []
    env_emotion = (_env("EMOTION") or "").lower() or None
    for p in paths:
        for s in load_stories(p):
            if s.emotion not in EMOTIONS:
                s.emotion = _emotion_from_filename(p) or (
                    env_emotion if env_emotion in EMOTIONS else s.emotion)
            out.append(s)
    print(f"[load] {len(out)} story/stories from {len(paths)} file(s) matching '{spec}'")
    return out


# =============================================================================== #
# 3. RULE-BASED VALIDATION + HALLUCINATION (basic mode)                           #
# =============================================================================== #

def rule_based_checks(stories: List[Story], expected_panels: Optional[int] = None) -> Dict[str, Any]:
    default_expected = expected_panels or int(_env("PANEL_COUNT", "6") or 6)
    results = []
    for i, s in enumerate(stories):
        # each story is validated against ITS OWN intended panel count (from _meta),
        # not one global number — the eval set deliberately varies panel count.
        expected = s.intended_panels or expected_panels or default_expected
        empty = [j for j, p in enumerate(s.panels) if len(p.strip()) < 5]
        wc = len(s.words)
        results.append({
            "index": i,
            "expected_panels": expected,
            "panel_count": len(s.panels),
            "panel_count_ok": len(s.panels) == expected,
            "empty_or_tiny_panels": empty,
            "has_emotion_label": s.emotion is not None,
            "total_words": wc,
            "avg_words_per_panel": round(wc / max(1, len(s.panels)), 1),
        })
    n = len(results)
    pass_rate = sum(r["panel_count_ok"] and not r["empty_or_tiny_panels"] for r in results) / max(1, n)
    return {"default_expected_panels": default_expected, "n_stories": n,
            "structural_pass_rate": round(pass_rate, 3), "per_story": results}


# Lightweight hallucination proxy: contradiction / unsupported-entity heuristics.
# (A real check should use NLI; this is the rule-based fallback the README refers to.)
_NEGATION = re.compile(r"\b(no|not|never|n't)\b", re.I)


def hallucination_proxy(stories: List[Story]) -> Dict[str, Any]:
    flags = []
    for i, s in enumerate(stories):
        txt = s.full_text
        # crude self-contradiction signal: same noun-ish token asserted and negated
        sents = re.split(r"(?<=[.!?])\s+", txt)
        neg_sents = sum(1 for x in sents if _NEGATION.search(x))
        # emotion-consistency: does declared emotion vocabulary appear at all?
        emo = s.emotion or _env("EMOTION", "")
        emo_present = bool(emo) and (emo.lower() in txt.lower())
        flags.append({"index": i, "neg_sentence_ratio": round(neg_sents / max(1, len(sents)), 2),
                      "declared_emotion_surface_present": emo_present})
    return {"per_story": flags,
            "note": "Heuristic proxy only. For publication use an NLI-based check."}


# =============================================================================== #
# 4. DIVERSITY / REPETITION FAMILY (Xie 2023 reference-free, self-contained)       #
# =============================================================================== #

def _ngrams(tokens: Sequence[str], n: int) -> List[Tuple[str, ...]]:
    return [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]


def distinct_n(stories: List[Story], n: int = 3) -> float:
    total, distinct = 0, set()
    for s in stories:
        grams = _ngrams(s.words, n)
        total += len(grams)
        distinct.update(grams)
    return round(100.0 * len(distinct) / max(1, total), 2)


def lexical_repetition(stories: List[Story], n: int = 4, min_count: int = 3) -> float:
    """% of n-grams (within a story) that occur >= min_count times. Lower is better."""
    ratios = []
    for s in stories:
        grams = _ngrams(s.words, n)
        if not grams:
            continue
        c = Counter(grams)
        repeated = sum(v for v in c.values() if v >= min_count)
        ratios.append(repeated / len(grams))
    return round(100.0 * (sum(ratios) / max(1, len(ratios))), 2)


def self_bleu(stories: List[Story], n: int = 4, max_pairs: int = 2000) -> Optional[float]:
    """Inter-story diversity: lower => more diverse. Uses sacrebleu if available."""
    try:
        import sacrebleu  # type: ignore
    except Exception:
        return None
    texts = [s.full_text for s in stories if s.full_text]
    if len(texts) < 2:
        return None
    scores, pairs = [], 0
    for i, hyp in enumerate(texts):
        refs = texts[:i] + texts[i + 1:]
        if not refs:
            continue
        # sacrebleu expects list-of-references aligned per-hypothesis
        bleu = sacrebleu.sentence_bleu(hyp, refs[:50]).score
        scores.append(bleu)
        pairs += 1
        if pairs >= max_pairs:
            break
    return round(sum(scores) / max(1, len(scores)), 2)


def mean_length(stories: List[Story]) -> float:
    return round(sum(len(s.words) for s in stories) / max(1, len(stories)), 1)


# =============================================================================== #
# 5. REFERENCE-BASED METRICS (only valid vs YOUR OWN refs, never vs paper numbers) #
# =============================================================================== #

def rouge_scores(hyps: List[str], refs: List[str]) -> Optional[Dict[str, float]]:
    try:
        from rouge_score import rouge_scorer  # type: ignore
    except Exception:
        return None
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    agg = {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}
    for h, r in zip(hyps, refs):
        sc = scorer.score(r, h)
        for k in agg:
            agg[k] += sc[k].fmeasure
    n = max(1, len(hyps))
    return {k: round(100.0 * v / n, 2) for k, v in agg.items()}


def bertscore_f1(hyps: List[str], refs: List[str], lang: str = "en") -> Optional[float]:
    try:
        from bert_score import score as bs  # type: ignore
    except Exception:
        return None
    P, R, F = bs(hyps, refs, lang=lang, rescale_with_baseline=False)
    return round(100.0 * float(F.mean()), 2)


def corpus_bleu(hyps: List[str], refs: List[str]) -> Optional[float]:
    try:
        import sacrebleu  # type: ignore
    except Exception:
        return None
    return round(sacrebleu.corpus_bleu(hyps, [refs]).score, 2)


def meteor_scores(hyps: List[str], refs: List[str]) -> Optional[float]:
    """Mean METEOR (0-100). Reference-based. Uses NLTK; downloads wordnet on first run."""
    try:
        import nltk  # type: ignore
        from nltk.translate.meteor_score import meteor_score  # type: ignore
    except Exception:
        return None
    for res, path in (("wordnet", "corpora/wordnet"),
                      ("omw-1.4", "corpora/omw-1.4"),
                      ("punkt", "tokenizers/punkt")):
        try:
            nltk.data.find(path)
        except LookupError:
            try:
                nltk.download(res, quiet=True)
            except Exception:
                pass
    total = 0.0
    for h, r in zip(hyps, refs):
        # newer NLTK expects pre-tokenised: references = list[list[str]], hyp = list[str]
        try:
            total += meteor_score([r.split()], h.split())
        except Exception:
            total += meteor_score([r], h)  # very old NLTK string API
    return round(100.0 * total / max(1, len(hyps)), 2)


def reference_based_report(hyps: List[str], refs: List[str]) -> Dict[str, Any]:
    """ROUGE-1/2/L, METEOR, BERTScore-F1 (+ Corpus-BLEU) against YOUR references.
    None for any metric whose library is missing. Paper columns do not exist for
    ROUGE-L/METEOR (neither paper reports them)."""
    rg = rouge_scores(hyps, refs) or {}
    return {
        "n_pairs": min(len(hyps), len(refs)),
        "ROUGE-1_F1": rg.get("rouge1"),
        "ROUGE-2_F1": rg.get("rouge2"),
        "ROUGE-L_F1": rg.get("rougeL"),
        "METEOR": meteor_scores(hyps, refs),
        "BERTScore_F1": bertscore_f1(hyps, refs),
        "Corpus_BLEU": corpus_bleu(hyps, refs),
        "_note": ("All reference-based (vs YOUR --refs). Scores 0-100. "
                  "Neither Fan'18 nor Xie'23 reports ROUGE-L/METEOR, so these are "
                  "MoodWeaver-only; both papers caution lexical-overlap metrics "
                  "track story quality weakly."),
    }


# =============================================================================== #
# 6. PERPLEXITY (Fan 2018 fluency; flagged non-cross-comparable)                  #
# =============================================================================== #

def perplexity(stories: List[Story], model_path: str = MODEL_PATH,
               max_len: int = 1024) -> Optional[float]:
    """Mean per-token perplexity of the MERGED model on its own generations.
    Use only to rank your own variants -- NOT to compare against the papers."""
    try:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
    except Exception as e:
        print(f"[perplexity] transformers/torch unavailable: {e}", file=sys.stderr)
        return None
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype="auto")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    nlls, n_tok = [], 0
    with torch.no_grad():
        for s in stories:
            text = s.full_text
            if not text:
                continue
            ids = tok(text, return_tensors="pt", truncation=True,
                      max_length=max_len).input_ids.to(device)
            if ids.size(1) < 2:
                continue
            out = model(ids, labels=ids)
            nlls.append(out.loss.item() * (ids.size(1) - 1))
            n_tok += (ids.size(1) - 1)
    if n_tok == 0:
        return None
    return round(math.exp(sum(nlls) / n_tok), 2)


# =============================================================================== #
# 7. EMOTION-CONDITIONING ACCURACY (our adaptation of Fan 2018 prompt-ranking)     #
# =============================================================================== #
#
# Fan et al. measure whether a generated story actually DEPENDS on its prompt by
# checking if the right story can be paired back to the right prompt. MoodWeaver's
# conditioning input is the EMOTION. So we ask: given a story, can a scorer recover
# the emotion it was generated from? High accuracy => the model genuinely conditions
# on emotion (not emitting generic text). This needs a set of stories whose true
# emotion is known (e.g. generate one story per EMOTIONS label).

def emotion_conditioning_accuracy(
    stories: List[Story],
    method: str = "embedding",
) -> Optional[Dict[str, Any]]:
    labelled = [s for s in stories if s.emotion in EMOTIONS]
    if len(labelled) < 2:
        print("[conditioning] need >=2 stories with known emotion labels "
              "(generate one per emotion). Skipping.", file=sys.stderr)
        return None

    if method == "embedding":
        try:
            from sentence_transformers import SentenceTransformer, util  # type: ignore
        except Exception as e:
            print(f"[conditioning] sentence-transformers unavailable: {e}", file=sys.stderr)
            return None
        enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        # Emotion "descriptor" anchors. Predict the nearest anchor for each story.
        anchors = {
            "sad": "a sombre, heavy, sorrowful story about loss and low mood",
            "angry": "a tense, furious, confrontational story full of anger",
            "tired": "a weary, exhausted, drained, low-energy story",
            "happy": "a bright, joyful, uplifting, cheerful story",
            "anxious": "a nervous, worried, fearful, restless, anxious story",
            "grief": "a mournful story of deep grief, mourning and bereavement",
        }
        a_emb = {k: enc.encode(v, convert_to_tensor=True) for k, v in anchors.items()}
        correct, conf = 0, []
        for s in labelled:
            s_emb = enc.encode(s.full_text, convert_to_tensor=True)
            sims = {k: float(util.cos_sim(s_emb, a_emb[k])) for k in anchors}
            pred = max(sims, key=sims.get)
            correct += int(pred == s.emotion)
            conf.append({"true": s.emotion, "pred": pred, "sims": {k: round(v, 3) for k, v in sims.items()}})
        acc = correct / len(labelled)
        return {"method": "embedding-anchor", "accuracy": round(acc, 3),
                "n": len(labelled), "chance": round(1 / len(EMOTIONS), 3), "detail": conf}
    return None


# =============================================================================== #
# 8. LLM-JUDGE (Gemini) — Xie 2023 5-aspect quality, 1-5 scale                     #
# =============================================================================== #

JUDGE_ASPECTS = ["fluency", "coherence", "relatedness", "interestingness", "logicality"]

JUDGE_PROMPT = """You are an expert story-quality annotator. Rate the STORY below on a 1-5 integer scale (1=worst, 5=best) for each aspect. Use the definitions exactly.

- fluency: grammatical correctness and natural sentence flow.
- coherence: the story hangs together; events connect sensibly across panels.
- relatedness: the story clearly reflects the intended EMOTION/condition below.
- interestingness: how engaging and non-generic the story is.
- logicality: adherence to commonsense; no contradictions.

INTENDED EMOTION: {emotion}

STORY:
{story}

Respond with ONLY a compact JSON object, no prose, no markdown:
{{"fluency": <int>, "coherence": <int>, "relatedness": <int>, "interestingness": <int>, "logicality": <int>}}"""


def _gemini_generate(prompt: str, model: str = "gemini-1.5-flash") -> Optional[str]:
    if not GEMINI_API_KEY:
        print("[judge] GEMINI_API_KEY not set.", file=sys.stderr)
        return None
    try:
        import google.generativeai as genai  # type: ignore
    except Exception as e:
        print(f"[judge] google-generativeai unavailable: {e}", file=sys.stderr)
        return None
    genai.configure(api_key=GEMINI_API_KEY)
    m = genai.GenerativeModel(model)
    try:
        resp = m.generate_content(prompt)
        return resp.text
    except Exception as e:
        print(f"[judge] generation error: {e}", file=sys.stderr)
        return None


def _parse_judge_json(text: str) -> Optional[Dict[str, int]]:
    if not text:
        return None
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return {a: int(obj[a]) for a in JUDGE_ASPECTS if a in obj}
    except Exception:
        return None


def llm_judge(stories: List[Story], model: str = "gemini-1.5-flash") -> Optional[Dict[str, Any]]:
    if LLM_PROVIDER != "gemini":
        print(f"[judge] LLM_PROVIDER={LLM_PROVIDER} not wired; only gemini implemented.",
              file=sys.stderr)
    per_story, sums = [], {a: 0.0 for a in JUDGE_ASPECTS}
    counted = 0
    for i, s in enumerate(stories):
        if not s.full_text:
            continue
        prompt = JUDGE_PROMPT.format(emotion=s.emotion or _env("EMOTION", "unknown"),
                                     story=s.full_text[:6000])
        raw = _gemini_generate(prompt, model=model)
        scores = _parse_judge_json(raw or "")
        if not scores:
            continue
        per_story.append({"index": i, **scores})
        for a in JUDGE_ASPECTS:
            if a in scores:
                sums[a] += scores[a]
        counted += 1
    if counted == 0:
        return None
    means = {a: round(sums[a] / counted, 2) for a in JUDGE_ASPECTS}
    means["overall"] = round(sum(means[a] for a in JUDGE_ASPECTS) / len(JUDGE_ASPECTS), 2)
    return {"scale": "1-5 (higher better)", "n_scored": counted,
            "aspect_means": means, "per_story": per_story}


# =============================================================================== #
# 9. HINDI TRANSLATION QUALITY (MoodWeaver-specific; papers are English-only)      #
# =============================================================================== #
#
# The two papers do not cover translation, so this is a MoodWeaver extension.
# Reference-free signal: round-trip (back-translation) semantic consistency between
# the English source and the Hindi output. If you have human Hindi references,
# prefer chrF++/COMET instead.

def hindi_translation_quality(
    en_path: str = OUTPUT_FILE,
    hi_path: str = TRANSLATED_OUTPUT_FILE,
) -> Optional[Dict[str, Any]]:
    if not (os.path.exists(en_path) and os.path.exists(hi_path)):
        print(f"[hindi] need both {en_path} and {hi_path}.", file=sys.stderr)
        return None
    try:
        from sentence_transformers import SentenceTransformer, util  # type: ignore
    except Exception as e:
        print(f"[hindi] sentence-transformers unavailable: {e}", file=sys.stderr)
        return None
    en_stories = load_stories(en_path)
    hi_stories = load_stories(hi_path)
    if len(en_stories) != len(hi_stories):
        print("[hindi] story counts differ; aligning by min length.", file=sys.stderr)
    # multilingual encoder -> cross-lingual semantic similarity (source vs translation)
    enc = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    sims = []
    for en, hi in zip(en_stories, hi_stories):
        e = enc.encode(en.full_text, convert_to_tensor=True)
        h = enc.encode(hi.full_text, convert_to_tensor=True)
        sims.append(float(util.cos_sim(e, h)))
    if not sims:
        return None
    return {
        "metric": "cross-lingual semantic similarity (EN source vs HI output)",
        "model": "paraphrase-multilingual-MiniLM-L12-v2",
        "mean_similarity": round(sum(sims) / len(sims), 3),
        "min_similarity": round(min(sims), 3),
        "n": len(sims),
        "note": ("Reference-free adequacy proxy. For a paper, add chrF++ and COMET "
                 "against human Hindi references; IndicTrans2 is typically scored that way."),
    }


# =============================================================================== #
# 10. BENCHMARK TABLE RENDERING                                                   #
# =============================================================================== #

def _fmt(v: Any) -> str:
    if v is None:
        return "  —  "
    if isinstance(v, float):
        return f"{v:>6.2f}"
    return f"{str(v):>6}"


_NA = "n/a"  # paper does not measure this construct


def _cell(v: Any) -> str:
    if v is None:
        return f"{'·':>13}"      # MoodWeaver value not computed this run
    if v == _NA:
        return f"{_NA:>13}"
    if isinstance(v, float):
        return f"{v:>13.2f}"
    return f"{str(v):>13}"


def render_benchmark(moodweaver: Dict[str, Any]) -> str:
    """One MoodWeaver-centric table: my model vs each paper's headline system.

    Columns: MoodWeaver | Xie'23 GPT-3 | Xie'23 human | Fan'18 best.
    Rows grouped by construct. 'n/a' = that paper never reported the construct;
    '·' = MoodWeaver value not computed in this run (enable the relevant flag).
    """
    L: List[str] = []
    add = L.append

    div = moodweaver.get("diversity", {})
    judge = (moodweaver.get("llm_judge") or {}).get("aspect_means", {})
    cond = moodweaver.get("conditioning") or {}
    ppl = moodweaver.get("perplexity")
    xie_g = PAPER_BENCHMARKS["xie2023"]["automatic_WP"]["GPT-3"]
    xie_h = PAPER_BENCHMARKS["xie2023"]["automatic_WP"]["human"]
    xie_gj = PAPER_BENCHMARKS["xie2023"]["human_GPT3"]   # per-aspect humans (None until filled)

    systems = ["MoodWeaver", "Xie'23 GPT-3", "Xie'23 human", "Fan'18 best"]

    add("=" * 88)
    add("MOODWEAVER  vs  THE PAPERS   (my model = first column)")
    add("=" * 88)
    add("  {:<26}".format("metric  (↑/↓ = better)") + "".join(f"{s:>13}" for s in systems))
    add("  " + "-" * 86)

    def row(label: str, mw: Any, g: Any, h: Any, f: Any) -> None:
        add("  {:<26}".format(label) + _cell(mw) + _cell(g) + _cell(h) + _cell(f))

    # -- Quality: 5 aspects (Xie human aspects; MoodWeaver via Gemini judge) ---- #
    add("  STORY QUALITY  (1-5; MoodWeaver=Gemini judge, Xie=human)")
    for a in JUDGE_ASPECTS:
        row(f"  {a} ↑", judge.get(a), xie_gj.get(a), xie_gj.get(a), _NA)
    row("  overall ↑", judge.get("overall"), None, None, _NA)

    # -- Diversity / repetition (Xie reference-free, WP split) ----------------- #
    add("  DIVERSITY / REPETITION  (Xie WritingPrompts split)")
    row("  Distinct-3 ↑", div.get("distinct_3"), xie_g["D3"], xie_h["D3"], _NA)
    row("  Self-BLEU ↓", div.get("self_bleu"), xie_g["SBL"], xie_h["SBL"], _NA)
    row("  Lexical-Rep ↓", div.get("lexical_repetition"), xie_g["LRn"], xie_h["LRn"], _NA)
    row("  Length (words)", div.get("mean_length"), xie_g["LEN"], xie_h["LEN"], _NA)

    # -- Conditioning dependence (Fan prompt-ranking <-> emotion accuracy) ------ #
    add("  CONDITIONING DEPENDENCE  (does output depend on its input?)")
    row("  accuracy ↑", cond.get("accuracy"), _NA, _NA, ">chance")
    row("  (chance baseline)", cond.get("chance"), _NA, _NA, 0.10)

    # -- Fluency / perplexity (flagged: NOT cross-comparable) ------------------ #
    add("  FLUENCY / PERPLEXITY  ↓   ⚠ NOT cross-comparable (tokenizer+corpus differ)")
    row("  perplexity ↓", ppl, _NA, _NA, 36.56)

    # -- Hindi (MoodWeaver-only) ----------------------------------------------- #
    hi = moodweaver.get("hindi")
    if hi:
        add("  HINDI LAYER  (MoodWeaver-only; neither paper covers translation)")
        row("  EN↔HI similarity ↑", hi.get("mean_similarity"), _NA, _NA, _NA)

    add("  " + "-" * 86)
    add("  Legend:  · = not computed this run (enable --judge/--conditioning/--perplexity)")
    add("           n/a = paper never reported this construct")
    add("  Comparable: quality aspects + diversity.  Adapted: conditioning (Fan chance=0.10,")
    add("  MoodWeaver chance=1/6=0.167).  Flagged: perplexity (rank your own variants only).")
    add("")
    add("  Xie'23 GPT-3 per-aspect quality (Table 4) left blank until you read them off the")
    add("  PDF / their released annotations — not invented here.")
    add("=" * 88)
    add("  [P1] Fan et al. ACL 2018  https://aclanthology.org/P18-1082/")
    add("  [P2] Xie et al. INLG 2023 https://aclanthology.org/2023.inlg-main.23/")
    return "\n".join(L)


# =============================================================================== #
# 11. ORCHESTRATION                                                               #
# =============================================================================== #

def run_papers_benchmark(args: argparse.Namespace) -> None:
    stories = load_many(args.input)

    mw: Dict[str, Any] = {}

    # Diversity family is cheap and dependency-light -> always run.
    mw["diversity"] = {
        "distinct_3": distinct_n(stories, 3),
        "lexical_repetition": lexical_repetition(stories, 4, 3),
        "self_bleu": self_bleu(stories),
        "mean_length": mean_length(stories),
    }

    if args.judge:
        mw["llm_judge"] = llm_judge(stories)
    if args.conditioning:
        mw["conditioning"] = emotion_conditioning_accuracy(stories)
    if args.perplexity:
        mw["perplexity"] = perplexity(stories, MODEL_PATH)
    if args.hindi:
        mw["hindi"] = hindi_translation_quality(args.input, args.hindi_input)

    print("\n" + render_benchmark(mw))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump({"moodweaver": mw, "papers": PAPER_BENCHMARKS}, fh,
                      ensure_ascii=False, indent=2)
        print(f"\n[write] machine-readable results -> {args.json_out}")


def run_basic(args: argparse.Namespace) -> None:
    stories = load_many(args.input)
    print()

    print("== Rule-based structural validation ==")
    rb = rule_based_checks(stories)
    print(json.dumps(rb, ensure_ascii=False, indent=2))

    print("\n== Hallucination proxy ==")
    print(json.dumps(hallucination_proxy(stories), ensure_ascii=False, indent=2))

    if args.perplexity or args.all:
        print("\n== Perplexity (own-variant ranking only) ==")
        print({"perplexity": perplexity(stories, MODEL_PATH)})

    if args.nlp or args.all or args.refbased:
        if not args.refs:
            print("\n[nlp] needs --refs <ref.json ...> (reference-based metrics "
                  "compare against gold stories); skipping ROUGE/METEOR/BERTScore.")
        else:
            hyps = [s.full_text for s in stories]
            refs_stories: List[Story] = []
            for rp in args.refs:
                refs_stories.extend(load_many(rp))
            refs = [s.full_text for s in refs_stories][:len(hyps)]
            hyps = hyps[:len(refs)]
            rep = reference_based_report(hyps, refs)
            print("\n== Reference-based metrics (MoodWeaver vs YOUR refs) ==")
            for k in ("n_pairs", "ROUGE-1_F1", "ROUGE-2_F1", "ROUGE-L_F1",
                      "METEOR", "BERTScore_F1", "Corpus_BLEU"):
                print(f"   {k:<14}: {rep[k]}")
            print(f"   note: {rep['_note']}")


def run_compare(args: argparse.Namespace) -> None:
    a_stories = load_stories(args.compare[0])
    b_stories = load_stories(args.compare[1])
    print(f"[compare] A={args.compare[0]} ({len(a_stories)})  "
          f"B={args.compare[1]} ({len(b_stories)})\n")
    for name, st in (("A", a_stories), ("B", b_stories)):
        print(f"-- {name} --")
        print({"distinct_3": distinct_n(st, 3),
               "lexical_repetition": lexical_repetition(st, 4, 3),
               "self_bleu": self_bleu(st),
               "mean_length": mean_length(st),
               "perplexity": perplexity(st, MODEL_PATH) if args.all or args.perplexity else None})


def _model_label(stories: List[Story], folder: str) -> str:
    for s in stories:
        if s.model_used:
            return str(s.model_used)
    return os.path.basename(os.path.normpath(folder))


def run_models(args: argparse.Namespace) -> None:
    """Side-by-side ablation across model folders (e.g. merged vs Mistral vs Qwen).
    Auto-labels each column from _meta.model_used; same shared metrics for all."""
    specs = args.models
    cols: List[Tuple[str, List[Story]]] = []
    for spec in specs:
        label, _, path = spec.partition("=")
        if not path:                      # no explicit label -> infer
            path, label = label, ""
        st = load_many(path)
        cols.append((label or _model_label(st, path), st))

    metrics: Dict[str, Dict[str, Any]] = {}
    for label, st in cols:
        rb = rule_based_checks(st)
        m = {
            "n_stories": len(st),
            "struct_pass_rate": rb["structural_pass_rate"],
            "avg_words": round(sum(len(s.words) for s in st) / max(1, len(st)), 1),
            "distinct_3": distinct_n(st, 3),
            "self_bleu": self_bleu(st),
            "lexical_rep": lexical_repetition(st, 4, 3),
            "mean_length": mean_length(st),
        }
        if args.conditioning:
            c = emotion_conditioning_accuracy(st)
            m["cond_accuracy"] = c["accuracy"] if c else None
        if args.judge:
            j = llm_judge(st)
            m["judge_overall"] = (j or {}).get("aspect_means", {}).get("overall")
        if args.perplexity:
            m["ppl_under_merged"] = perplexity(st, MODEL_PATH)
        metrics[label] = m

    labels = [lbl for lbl, _ in cols]
    rows = [("n_stories", "stories", 0), ("struct_pass_rate", "struct pass ↑", 1),
            ("avg_words", "avg words", 0), ("distinct_3", "Distinct-3 ↑", 1),
            ("self_bleu", "Self-BLEU ↓", -1), ("lexical_rep", "Lexical-Rep ↓", -1),
            ("mean_length", "length", 0)]
    if args.conditioning:
        rows.append(("cond_accuracy", "cond-acc ↑", 1))
    if args.judge:
        rows.append(("judge_overall", "judge overall ↑", 1))
    if args.perplexity:
        rows.append(("ppl_under_merged", "PPL/merged ↓", -1))

    w = max(12, max(len(l) for l in labels) + 2)
    print("\n" + "=" * (22 + w * len(labels)))
    print("MODEL ABLATION  (merged vs base models, same prompts)")
    print("=" * (22 + w * len(labels)))
    print("  {:<18}".format("metric") + "".join(f"{l:>{w}}" for l in labels) + f"{'best':>10}")
    print("  " + "-" * (18 + w * len(labels) + 10))

    def cell(v: Any) -> str:
        if v is None:
            return f"{'—':>{w}}"
        if isinstance(v, float):
            return f"{v:>{w}.3f}"
        return f"{v:>{w}}"

    for key, label, direction in rows:
        vals = [metrics[l].get(key) for l in labels]
        best = ""
        nums = [(l, v) for l, v in zip(labels, vals) if isinstance(v, (int, float))]
        if direction in (1, -1) and len(nums) >= 2:
            best = (max if direction == 1 else min)(nums, key=lambda x: x[1])[0]
        print("  {:<18}".format(label) + "".join(cell(v) for v in vals) + f"{best[:9]:>10}")
    print("=" * (22 + w * len(labels)))
    print("  Same emotions x panels across models => differences are the model's,")
    print("  not the prompt's. struct-pass exposes base models emitting malformed/empty")
    print("  panels (the value the merge is meant to add). Run with --judge --conditioning")
    print("  for quality + emotion-fidelity columns. PPL is scored under the MERGED model.")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(metrics, fh, ensure_ascii=False, indent=2)
        print(f"\n[write] {args.json_out}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="MoodWeaver evaluation + paper benchmarking")
    p.add_argument("--input", default=OUTPUT_FILE,
                   help=f"story JSON to evaluate (default: {OUTPUT_FILE})")
    # documented flags
    p.add_argument("--perplexity", action="store_true", help="compute perplexity")
    p.add_argument("--nlp", action="store_true", help="ROUGE/BERTScore vs --refs")
    p.add_argument("--refbased", action="store_true",
                   help="ROUGE-1/2/L, METEOR, BERTScore-F1 vs --refs (your model only)")
    p.add_argument("--all", action="store_true", help="run all basic metrics")
    p.add_argument("--refs", nargs="+", help="reference story JSON files")
    p.add_argument("--compare", nargs=2, metavar=("A.json", "B.json"),
                   help="compare two model outputs")
    p.add_argument("--models", nargs="+", metavar="[label=]folder",
                   help="ablation across model folders, e.g. "
                        "merged=eval_set mistral=eval_set_mistral qwen=eval_set_qwen")
    # new benchmark flags
    p.add_argument("--papers", action="store_true",
                   help="benchmark against Fan 2018 and Xie 2023")
    p.add_argument("--judge", action="store_true",
                   help="[papers] run Gemini 5-aspect quality judge")
    p.add_argument("--conditioning", action="store_true",
                   help="[papers] emotion-conditioning accuracy (Fan prompt-ranking analog)")
    p.add_argument("--hindi", action="store_true",
                   help="[papers] evaluate Hindi translation quality")
    p.add_argument("--hindi-input", default=TRANSLATED_OUTPUT_FILE,
                   help=f"Hindi story JSON (default: {TRANSLATED_OUTPUT_FILE})")
    p.add_argument("--json-out", help="write machine-readable results here")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.models:
            run_models(args)
        elif args.compare:
            run_compare(args)
        elif args.papers:
            run_papers_benchmark(args)
        else:
            run_basic(args)
    except FileNotFoundError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())