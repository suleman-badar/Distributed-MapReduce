"""
coordinator.py - Code executed by MPI rank 0.

The coordinator never maps text itself when workers exist. Its jobs are:
  1. PARTITION the text into chunks (never splitting a word).
  2. DISTRIBUTE chunks to workers (TAG_TASK).
  3. COLLECT intermediate counts (TAG_RESULT) or failures (TAG_ERROR).
  4. RETRY / REASSIGN failed tasks, up to `max_retries` times.
  5. SHUFFLE/GROUP and REDUCE the intermediate results.
  6. Record a timing breakdown for every phase.

Two load-balancing strategies are provided:

  static  (default) - exactly one chunk per worker, fixed assignment.
                      Simple and predictable; the minimum implementation.
  dynamic           - many smaller chunks in a task queue. A worker that
                      finishes gets the next chunk, so fast workers do more.

Only blocking comm.send / comm.recv are used, in an order that cannot deadlock:
the coordinator never sends a worker a second task before it has received
that worker's answer to the first one.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Iterable, Sequence
from typing import Any, Optional

from mpi4py import MPI

from mapper import map_chunk
from partitioner import split_text
from protocol import (
    ErrorMessage,
    JobStats,
    ReportedStrategy,
    ResultMessage,
    Strategy,
    TAG_ERROR,
    TAG_RESULT,
    TAG_TASK,
    TAG_TERMINATE,
    TaskMessage,
    WordCounts,
)
from reducer import reduce_all, shuffle_and_group
from utils import now


class JobState:
    """Book-keeping for one MapReduce job (results, failures, timings)."""

    def __init__(
        self,
        tasks: dict[int, TaskMessage],
        max_retries: int,
        verbose: bool,
    ) -> None:
        self.tasks: dict[int, TaskMessage] = tasks          # task_id -> task dict
        self.max_retries: int = max_retries
        self.verbose: bool = verbose
        self.results: dict[int, WordCounts] = {}            # task_id -> local counts dict
        self.failed_tasks: dict[int, str] = {}              # task_id -> last error message
        self.error_log: list[str] = []                      # every error that happened
        self.retries: int = 0
        self.compute_per_worker: dict[int, float] = {}      # worker rank -> seconds

    def log(self, message: str) -> None:
        if self.verbose:
            print(f"  [coordinator] {message}", flush=True)

    def record_result(self, message: ResultMessage) -> None:
        """Store a TAG_RESULT message."""
        self.results[message["task_id"]] = message["counts"]
        worker = message["worker"]
        self.compute_per_worker[worker] = (
            self.compute_per_worker.get(worker, 0.0) + message["compute_time"]
        )

    def record_error(self, message: ErrorMessage) -> Optional[TaskMessage]:
        """
        Store a TAG_ERROR message. Returns the task to retry, or None if the
        task has used up all its retries (it is then reported as failed).
        """
        task_id = message["task_id"]
        text = f"task {task_id} failed on worker {message['worker']}: {message['error']}"
        self.error_log.append(text)
        print(f"  [coordinator] ERROR: {text}", flush=True)  # errors always shown

        if task_id is None:
            return None
        task = self.tasks.get(task_id)
        if task is None:
            return None
        if task["attempt"] < self.max_retries:
            self.retries += 1
            # A retry is a fresh attempt; injected failures only hit attempt 0
            # (they model a transient fault), so the retry can succeed.
            retry: TaskMessage = {
                "task_id": task["task_id"],
                "attempt": task["attempt"] + 1,
                "text": task["text"],
                "simulate_failure": False,
            }
            self.tasks[task_id] = retry
            self.log(f"retrying task {task_id} (attempt {retry['attempt']} of {self.max_retries})")
            return retry
        self.failed_tasks[task_id] = message["error"]
        print(f"  [coordinator] task {task_id} FAILED permanently after "
              f"{task['attempt'] + 1} attempt(s)", flush=True)
        return None
