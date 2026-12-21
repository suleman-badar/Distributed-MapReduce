"""
Automated correctness tests.

Run with:   python -m pytest -v tests/

The unit tests need no MPI. The integration tests launch real MPI jobs with
mpiexec (2 and 4 processes) and are skipped if mpiexec cannot be found.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from typing import Optional

import pytest

PROJECT_DIR: str = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

from mapper import InvalidTaskError, map_chunk          # noqa: E402
from partitioner import split_text                       # noqa: E402
from protocol import RunSummary, WordCounts              # noqa: E402
from reducer import reduce_all, shuffle_and_group        # noqa: E402
from sequential import sequential_word_count             # noqa: E402
from utils import compare_counts, tokenize               # noqa: E402

SMALL_DATASET: str = os.path.join(PROJECT_DIR, "datasets", "small.txt")
EMPTY_DATASET: str = os.path.join(PROJECT_DIR, "datasets", "empty.txt")

# Hand-checked expected output for datasets/small.txt.
SMALL_EXPECTED: WordCounts = {
    "the": 4, "apple": 3, "data": 3, "42": 2, "banana": 2, "computer": 2,
    "didn't": 2, "dog": 2, "systems": 2, "2024": 1, "a": 1, "and": 1, "are": 1,
    "brown": 1, "can": 1, "care": 1, "cherry": 1, "chunks": 1, "distributed": 1,
    "existed": 1, "failure": 1, "fox": 1, "in": 1, "jumps": 1, "know": 1,
    "lazy": 1, "map": 1, "mapreduce": 1, "maps": 1, "of": 1, "over": 1, "own": 1,
    "processed": 1, "quick": 1, "reduce": 1, "reduces": 1, "render": 1,
    "said": 1, "she": 1, "shuffle": 1, "shuffles": 1, "unusable": 1, "where": 1,
    "workers": 1, "you": 1, "your": 1,
}


# --------------------------------------------------------------------------
# Tokenizer / normalization
# --------------------------------------------------------------------------
def test_tokenize_lowercases_and_strips_punctuation() -> None:
    assert tokenize("Apple, BANANA! apple.") == ["apple", "banana", "apple"]


def test_tokenize_keeps_internal_apostrophes_and_numbers() -> None:
    assert tokenize("Don't stop; it’s 2024!") == ["don't", "stop", "it's", "2024"]


def test_tokenize_empty_and_punctuation_only() -> None:
    assert tokenize("") == []
    assert tokenize("  ... --- !!! ") == []


# --------------------------------------------------------------------------
# Map, shuffle, reduce
# --------------------------------------------------------------------------
def test_map_example_from_specification() -> None:
    assert map_chunk("apple banana apple") == {"apple": 2, "banana": 1}


def test_map_rejects_invalid_task() -> None:
    with pytest.raises(InvalidTaskError):
        map_chunk(None)


def test_shuffle_groups_and_reduce_sums() -> None:
    partials = [{"apple": 2, "banana": 1}, {"apple": 5, "cherry": 3}]
    grouped = shuffle_and_group(partials)
    assert dict(grouped) == {"apple": [2, 5], "banana": [1], "cherry": [3]}
    assert reduce_all(grouped) == {"apple": 7, "banana": 1, "cherry": 3}


# --------------------------------------------------------------------------
# Partitioner
# --------------------------------------------------------------------------
def test_partition_count_and_reassembly() -> None:
    text = "one two three four five six seven eight nine ten"
    for n in range(1, 15):
        chunks = split_text(text, n)
        assert len(chunks) == n
        assert "".join(chunks) == text


@pytest.mark.parametrize("seed", range(20))
def test_partition_never_splits_a_word(seed: int) -> None:
    rng = random.Random(seed)
    words = ["alpha", "beta", "don't", "x", "LONGWORD" * 20, "a.b,c", "ünïcode"]
    text = "".join(rng.choice(words) + rng.choice([" ", "\n", "  ", "\t"])
                   for _ in range(rng.randint(0, 300)))
    expected = tokenize(text)
    for n in (1, 2, 3, 4, 7, 16):
        combined: list[str] = []
        for chunk in split_text(text, n):
            combined.extend(tokenize(chunk))
        assert combined == expected


def test_partition_rejects_zero_chunks() -> None:
    with pytest.raises(ValueError):
        split_text("abc", 0)


# --------------------------------------------------------------------------
# Sequential baseline and validation helper
# --------------------------------------------------------------------------
def test_sequential_small_dataset_matches_known_output() -> None:
    with open(SMALL_DATASET, encoding="utf-8") as handle:
        counts, elapsed = sequential_word_count(handle.read())
    assert counts == SMALL_EXPECTED
    assert elapsed >= 0


def test_sequential_empty_dataset() -> None:
    counts, _ = sequential_word_count("")
    assert counts == {}


def test_compare_counts_reports_mismatches() -> None:
    assert compare_counts({"a": 1}, {"a": 1}) == []
    assert compare_counts({"a": 1, "b": 2}, {"a": 3}) == [("a", 1, 3), ("b", 2, 0)]


# --------------------------------------------------------------------------
# Real MPI integration tests
# --------------------------------------------------------------------------
def find_mpiexec() -> Optional[str]:
    beside_python = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    if os.path.exists(beside_python):
        return beside_python
    return shutil.which("mpiexec")


MPIEXEC: Optional[str] = find_mpiexec()
needs_mpi = pytest.mark.skipif(MPIEXEC is None, reason="mpiexec not available")


def run_mpi(
    processes: int,
    dataset: str,
    tmp_path: Path,
    *extra: str,
) -> tuple[subprocess.CompletedProcess[str], Optional[RunSummary]]:
    assert MPIEXEC is not None
    json_path = tmp_path / "out.json"
    command = [MPIEXEC, "-n", str(processes), sys.executable,
               os.path.join(PROJECT_DIR, "main.py"), "--mode", "distributed",
               "--input", dataset, "--quiet", "--json-out", str(json_path), *extra]
    completed = subprocess.run(command, capture_output=True, text=True, timeout=120)
    summary: Optional[RunSummary] = (
        json.loads(json_path.read_text()) if json_path.exists() else None
    )
    return completed, summary


@needs_mpi
@pytest.mark.parametrize("processes", [1, 2, 4])
@pytest.mark.parametrize("strategy", ["static", "dynamic"])
def test_mpi_small_dataset_matches_sequential(
    processes: int,
    strategy: str,
    tmp_path: Path,
) -> None:
    completed, summary = run_mpi(processes, SMALL_DATASET, tmp_path,
                                 "--strategy", strategy)
    assert completed.returncode == 0, completed.stderr
    assert summary is not None
    assert summary["correct"] is True
    assert summary["num_words"] == sum(SMALL_EXPECTED.values())
    assert summary["unique_words"] == len(SMALL_EXPECTED)


@needs_mpi
def test_mpi_empty_dataset(tmp_path: Path) -> None:
    completed, summary = run_mpi(4, EMPTY_DATASET, tmp_path)
    assert completed.returncode == 0, completed.stderr
    assert summary is not None
    assert summary["correct"] is True and summary["num_words"] == 0


@needs_mpi
def test_mpi_missing_file_exits_cleanly(tmp_path: Path) -> None:
    completed, _ = run_mpi(2, str(tmp_path / "missing.txt"), tmp_path)
    assert completed.returncode == 1
    assert "not found" in completed.stderr


@needs_mpi
def test_mpi_transient_failure_is_retried(tmp_path: Path) -> None:
    completed, summary = run_mpi(4, SMALL_DATASET, tmp_path,
                                 "--simulate-failure", "0,1")
    assert completed.returncode == 0, completed.stderr
    assert summary is not None
    assert summary["retries"] == 2
    assert summary["failed_tasks"] == {}
    assert summary["correct"] is True


@needs_mpi
def test_mpi_permanent_failure_is_reported(tmp_path: Path) -> None:
    completed, summary = run_mpi(3, SMALL_DATASET, tmp_path,
                                 "--invalid-task", "0", "--max-retries", "1")
    assert completed.returncode == 2          # validation detects the gap
    assert summary is not None
    assert "0" in summary["failed_tasks"]     # JSON keys are strings
    assert summary["correct"] is False
