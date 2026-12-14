"""
mapper.py - The MAP phase.

A mapper turns one text chunk into intermediate (word, count) pairs.
Instead of emitting ("apple", 1) for every single occurrence, the mapper
aggregates locally first (this is the classic MapReduce "combiner"):

    "apple banana apple"  ->  {"apple": 2, "banana": 1}

That makes the message sent back to the coordinator much smaller.
"""

from __future__ import annotations

from collections import Counter
from typing import Optional

from utils import tokenize


class InvalidTaskError(Exception):
    """Raised when a task does not contain valid text to process."""


def map_chunk(text: Optional[str]) -> Counter[str]:
    """Map one chunk of text to a dictionary of local word counts."""
    if not isinstance(text, str):
        raise InvalidTaskError(f"expected a text chunk, got {type(text).__name__}")
    return Counter(tokenize(text))
