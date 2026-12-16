"""
reducer.py - The SHUFFLE/GROUP and REDUCE phases.

Shuffle/group: gather the intermediate dictionaries produced by all mappers
and group the counts that belong to the same word:

    worker 1: {"apple": 2, "banana": 1}
    worker 2: {"apple": 5, "cherry": 3}
        -> {"apple": [2, 5], "banana": [1], "cherry": [3]}

Reduce: sum each word's list of counts:

        -> {"apple": 7, "banana": 1, "cherry": 3}
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping

from protocol import WordCounts


def shuffle_and_group(
    intermediate_results: Iterable[Mapping[str, int]],
) -> defaultdict[str, list[int]]:
    """Group partial counts by word: {word: [count_from_mapper_1, ...]}."""
    grouped: defaultdict[str, list[int]] = defaultdict(list)
    for partial_counts in intermediate_results:
        for word, count in partial_counts.items():
            grouped[word].append(count)
    return grouped


def reduce_word(word: str, counts: Iterable[int]) -> int:
    """Reduce function for a single key: total frequency of `word`."""
    return sum(counts)


def reduce_all(grouped: Mapping[str, Iterable[int]]) -> WordCounts:
    """Apply the reduce function to every key; returns the final dictionary."""
    return {word: reduce_word(word, counts) for word, counts in grouped.items()}
