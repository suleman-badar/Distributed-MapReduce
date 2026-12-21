"""
utils.py - Shared helpers used by every part of the project.

The most important function here is `tokenize()`. BOTH the sequential baseline
and the distributed MapReduce workers call it, which guarantees that the two
implementations use exactly the same normalization rules. If they did not,
the correctness validation would be meaningless.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import os
import re
import time
from typing import Optional

CountMismatch = tuple[str, int, int]

# ---------------------------------------------------------------------------
# Tokenization / normalization rules (single source of truth)
# ---------------------------------------------------------------------------
# A "word" is a run of letters or digits, optionally joined by internal
# apostrophes (so "don't" and "o'clock" stay one word).
#   [^\W_]  = any Unicode letter or digit (\w without the underscore)
WORD_PATTERN: re.Pattern[str] = re.compile(r"[^\W_]+(?:'[^\W_]+)*")

# Typographic apostrophes are mapped to a plain ASCII apostrophe first.
_APOSTROPHE_TABLE: dict[int, str] = str.maketrans({"’": "'", "‘": "'", "ʼ": "'"})


def tokenize(text: str) -> list[str]:
    """
    Split text into normalized words.

    Rules:
      1. Convert curly apostrophes to "'".
      2. Lower-case everything (case-insensitive counting).
      3. Keep only letters/digits (and apostrophes *inside* a word);
         all other punctuation acts as a separator and is discarded.

    Example: "Apple, BANANA! apple's" -> ["apple", "banana", "apple's"]
    """
    return WORD_PATTERN.findall(text.translate(_APOSTROPHE_TABLE).lower())


# ---------------------------------------------------------------------------
# File input
# ---------------------------------------------------------------------------
class DatasetError(Exception):
    """Raised when the input dataset cannot be used."""


def read_text_file(path: str) -> str:
    """Read a UTF-8 text file and return its contents as one string."""
    if not path:
        raise DatasetError("No input file was given (use --input <file>).")
    if not os.path.exists(path):
        raise DatasetError(f"Input file not found: {path}")
    if not os.path.isfile(path):
        raise DatasetError(f"Input path is not a regular file: {path}")
    try:
        # errors="replace" means a stray invalid byte never crashes the run.
        with open(path, "r", encoding="utf-8", errors="replace") as handle:
            return handle.read()
    except OSError as error:
        raise DatasetError(f"Could not read {path}: {error}") from error


# ---------------------------------------------------------------------------
# Correctness validation
# ---------------------------------------------------------------------------
def compare_counts(
    expected: Mapping[str, int],
    actual: Mapping[str, int],
) -> list[CountMismatch]:
    """
    Compare two word-frequency dictionaries.

    Returns a list of (word, expected_count, actual_count) tuples for every
    word whose count differs. An empty list means the results match exactly.
    """
    mismatches: list[CountMismatch] = []
    for word in set(expected) | set(actual):
        expected_count = expected.get(word, 0)
        actual_count = actual.get(word, 0)
        if expected_count != actual_count:
            mismatches.append((word, expected_count, actual_count))
    mismatches.sort()
    return mismatches


def print_validation(
    mismatches: Sequence[CountMismatch],
    max_rows: int = 20,
) -> None:
    """Pretty-print the outcome of compare_counts()."""
    print_heading("Correctness Validation (distributed vs sequential)")
    if not mismatches:
        print("  RESULT: PASS - word-frequency dictionaries match exactly.")
        return
    print(f"  RESULT: FAIL - {len(mismatches)} word(s) differ.")
    rows = [(w, e, a) for w, e, a in mismatches[:max_rows]]
    print_table(["Word", "Sequential", "Distributed"], rows, align="lrr")
    if len(mismatches) > max_rows:
        print(f"  ... and {len(mismatches) - max_rows} more")


# ---------------------------------------------------------------------------
# Timing and console output helpers
# ---------------------------------------------------------------------------
def now() -> float:
    """High-resolution wall-clock timer used for all measurements."""
    return time.perf_counter()


def format_seconds(seconds: float) -> str:
    """Human-friendly duration, e.g. 0.004213 -> '4.213 ms'."""
    if seconds < 1:
        return f"{seconds * 1000:.3f} ms"
    return f"{seconds:.4f} s"


def format_bytes(num_bytes: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if num_bytes < 1024 or unit == "GB":
            return f"{num_bytes:.1f} {unit}" if unit != "B" else f"{num_bytes} B"
        num_bytes /= 1024
    return f"{num_bytes} B"


def print_heading(title: str) -> None:
    print()
    print("=" * 64)
    print(f"  {title}")
    print("=" * 64)


def print_table(
    headers: Sequence[str],
    rows: Sequence[Sequence[object]],
    align: Optional[str] = None,
) -> None:
    """
    Print a simple aligned text table.
    `align` is an optional string with one letter per column: 'l' or 'r'.
    By default the first column is left-aligned and the others right-aligned.
    """
    if align is None:
        align = "l" + "r" * (len(headers) - 1)
    text_rows = [[str(cell) for cell in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in text_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    line = "  +" + "+".join("-" * (w + 2) for w in widths) + "+"
    print(line)
    print("  | " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |")
    print(line)
    for row in text_rows:
        cells = []
        for cell, width, side in zip(row, widths, align):
            cells.append(cell.rjust(width) if side == "r" else cell.ljust(width))
        print("  | " + " | ".join(cells) + " |")
    print(line)


def print_top_words(counts: Mapping[str, int], top_n: int) -> None:
    """Show the most frequent words plus a short summary."""
    total = sum(counts.values())
    print_heading(f"Top {top_n} Word Frequencies")
    print(f"  Total words: {total:,}   Unique words: {len(counts):,}")
    if not counts:
        print("  (dataset contains no words)")
        return
    # Sort by count descending, then alphabetically for a stable order.
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:top_n]
    rows = [(rank, word, f"{count:,}") for rank, (word, count) in enumerate(ranked, 1)]
    print_table(["Rank", "Word", "Count"], rows, align="rlr")
