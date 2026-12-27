"""Answer parsing, Hit@1, set F1, and paired bootstrap tests."""
import re
import string

import numpy as np

_BULLET = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+")
_PUNCT = set(string.punctuation)


def normalize(text):
    """Lower-case, then drop punctuation, articles, and extra spaces (as in the GNN-RAG evaluation)."""
    text = "".join(ch for ch in str(text).lower() if ch not in _PUNCT)
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    text = re.sub(r"\b(<pad>)\b", " ", text)
    return " ".join(text.split())


def matches(prediction, gold):
    return normalize(gold) in normalize(prediction)


def parse_answers(text, chat=True):
    """Split an LLM output into its list of answers.

    RoG-7B writes one answer per line. Chat LLMs may add bullets, numbers, or an opening line that ends in a colon.
    """
    lines = [line.strip() for line in str(text).strip().split("\n") if line.strip()]
    if not chat:
        return lines or [""]
    listed = [line for line in lines if _BULLET.match(line)]
    if listed:
        answers = [_BULLET.sub("", line) for line in listed]
    else:
        answers = [line for line in lines if not line.endswith(":")] or lines
    answers = [a.replace("**", "").strip() for a in answers]
    return [a for a in answers if a] or [""]


def hit_at_1(text, gold, chat=True):
    first = parse_answers(text, chat)[0]
    return int(any(matches(first, g) for g in gold))


def set_f1(text, gold, chat=True):
    answers = parse_answers(text, chat)
    precision = sum(any(matches(a, g) for g in gold) for a in answers) / len(answers)
    recall = sum(any(matches(a, g) for a in answers) for g in gold) / len(gold) if gold else 0.0
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def paired_bootstrap(diff, resamples=2000, seed=0):
    """Mean, 95% CI, and two-sided p-value of a paired difference, in points."""
    diff = np.asarray(diff, float)
    idx = np.random.default_rng(seed).integers(0, len(diff), size=(resamples, len(diff)))
    means = diff[idx].mean(axis=1)
    p = min(1.0, 2 * min((means <= 0).mean(), (means >= 0).mean()))
    return 100 * diff.mean(), 100 * np.quantile(means, 0.025), 100 * np.quantile(means, 0.975), p


def holm(p_values):
    """Holm-adjusted p-values."""
    p_values = np.asarray(p_values, float)
    adjusted, running = np.empty(len(p_values)), 0.0
    for rank, k in enumerate(np.argsort(p_values)):
        running = max(running, min(1.0, (len(p_values) - rank) * p_values[k]))
        adjusted[k] = running
    return adjusted
