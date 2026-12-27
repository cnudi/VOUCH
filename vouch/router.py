"""The VOUCH router: fuse the questions that the LLM answers least confidently from structural evidence."""
from collections import deque

import numpy as np


def route(confidence, budget=0.3):
    """Batch form. Return a boolean mask of the questions to fuse.

    confidence: one value per question, the mean token log-probability of the structure-only answer.
    budget:     share of questions that may call the semantic retriever.
    Ties are broken by question order.
    """
    confidence = np.asarray(confidence, float)
    k = int(round(budget * len(confidence)))
    fuse = np.zeros(len(confidence), bool)
    fuse[np.argsort(confidence, kind="stable")[:k]] = True
    return fuse


class OnlineRouter:
    """Online form. The threshold is the budget quantile of the confidence over a sliding window."""

    def __init__(self, budget=0.3, window=200, warmup=20):
        self.budget, self.warmup = budget, warmup
        self.recent = deque(maxlen=window)

    def should_fuse(self, confidence):
        fuse = len(self.recent) < self.warmup or confidence < np.quantile(self.recent, self.budget)
        self.recent.append(confidence)
        return bool(fuse)
