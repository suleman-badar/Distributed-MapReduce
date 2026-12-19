"""
generate_datasets.py - Create the sample datasets in datasets/.

  small.txt   - a short hand-written text (its exact counts are checked in tests)
  medium.txt  - generated, about  5 MB
  large.txt   - generated, about 50 MB
  empty.txt   - an empty file (edge-case test)

The generated text uses a fixed random seed, so every run produces identical
files. Words follow a Zipf-like distribution (a few very common words, many
rare ones) with mixed case, punctuation and apostrophes, like real prose.

Usage:
  python generate_datasets.py                 # all datasets
  python generate_datasets.py --medium-mb 10 --large-mb 100
"""

from __future__ import annotations

import argparse
import itertools
import os
import random

DATASET_DIR: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "datasets")

SMALL_TEXT: str = """\
Apple banana apple. Cherry, banana; APPLE!
The quick brown fox jumps over the lazy dog. The dog didn't care.
"Distributed systems," she said, "are systems where the failure of a
computer you didn't know existed can render your own computer unusable."
MapReduce maps, shuffles and reduces: map -> shuffle -> reduce.
Data, data, DATA - 42 workers processed 42 chunks in 2024.
"""

COMMON_WORDS: list[str] = """the of and to a in is that it was for on are as with his they at
be this from have or by one had not but what all were when we there can an your
which their said if do will each about how up out them then she many some so
these would other into has more her two like him see time could no make than
first been its who now people my made over did down only way find use may water
long little very after words called just where most know get through back much
before go good new write our used me man too any day same right look think also
around another came come work three word must because does part even place well
such here take why things help put years different away again off went old
number great tell men say small every found still between name should home big
give air line set own under read last never us left end along while might next
sound below saw something thought both few those always looked show large often
together asked house don't world going want school important until form food
keep children feet land side without boy once animals life enough took sometimes
four head above kind began almost live page got earth need far hand high year
mother light parts country father let night following picture being study second
eyes soon times story boys since white days ever paper hard near sentence better
best across during today others however sure means knew it's try told young miles
sun ways thing whole hear example heard several change answer room sea against
top turned learn point city play toward five using himself usually money seen
didn't car morning i'm body upon family later turn move face door cut done group
true leave color red friends pretty eat moon river""".split()

PUNCTUATION: list[str] = [".", ".", ",", ",", ",", ";", ":", "!", "?", " -", ""]


def make_vocabulary(rng: random.Random, size: int = 20000) -> list[str]:
    """Common English words plus made-up rare words (lots of unique keys)."""
    syllables = ["ka", "lo", "mi", "ra", "te", "su", "no", "vi", "be", "da",
                 "pe", "zu", "an", "or", "el", "is", "um", "ta", "qui", "sha"]
    vocabulary = list(COMMON_WORDS)
    seen = set(vocabulary)
    while len(vocabulary) < size:
        word = "".join(rng.choice(syllables) for _ in range(rng.randint(2, 4)))
        if word not in seen:
            seen.add(word)
            vocabulary.append(word)
    return vocabulary


def generate_text(target_bytes: int, seed: int) -> str:
    rng = random.Random(seed)
    vocabulary = make_vocabulary(rng)
    # Zipf-like weights: word at rank r has weight 1 / r.
    weights = [1.0 / rank for rank in range(1, len(vocabulary) + 1)]
    # Cumulative weights are computed once (much faster than passing weights).
    cum_weights = list(itertools.accumulate(weights))

    lines: list[str] = []
    written = 0
    while written < target_bytes:
        words = rng.choices(vocabulary, cum_weights=cum_weights, k=rng.randint(8, 18))
        words[0] = words[0].capitalize()
        for i in range(len(words)):
            roll = rng.random()
            if roll < 0.02:
                words[i] = words[i].upper()
            elif roll < 0.03:
                words[i] = str(rng.randint(0, 2025))
            elif roll < 0.10:
                words[i] += rng.choice(PUNCTUATION)
        line = " ".join(words) + rng.choice([".", "!", "?", "."])
        lines.append(line)
        written += len(line) + 1
    return "\n".join(lines) + "\n"


def write(name: str, text: str) -> None:
    os.makedirs(DATASET_DIR, exist_ok=True)
    path = os.path.join(DATASET_DIR, name)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(text)
    print(f"  wrote {path} ({len(text.encode('utf-8')):,} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sample datasets.")
    parser.add_argument("--medium-mb", type=float, default=5)
    parser.add_argument("--large-mb", type=float, default=50)
    args = parser.parse_args()

    write("small.txt", SMALL_TEXT)
    write("empty.txt", "")
    write("medium.txt", generate_text(int(args.medium_mb * 1024 * 1024), seed=1))
    write("large.txt", generate_text(int(args.large_mb * 1024 * 1024), seed=2))


if __name__ == "__main__":
    main()
