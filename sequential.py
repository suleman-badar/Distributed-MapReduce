"""
sequential.py - Single-process word count (the baseline).

This is the reference used for both correctness (the distributed result must
equal it exactly) and performance (Tseq in the speedup formula).
It deliberately uses the same `tokenize()` function as the MPI workers.
"""

from __future__ import annotations

from collections import Counter

from protocol import WordCounts
from utils import now, tokenize


def sequential_word_count(text: str) -> tuple[WordCounts, float]:
    """
    Count every word in `text` on one process.

    Returns (counts, elapsed_seconds). Only the counting is timed; reading the
    file from disk is excluded so that it is measured the same way as the
    distributed version (which also starts from text already in memory).
    """
    start = now()
    counts: WordCounts = dict(Counter(tokenize(text)))
    elapsed = now() - start
    return counts, elapsed
