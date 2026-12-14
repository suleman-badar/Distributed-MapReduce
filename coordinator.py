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


def make_tasks(
    chunks: Sequence[str],
    fail_tasks: Iterable[int] = (),
    invalid_tasks: Iterable[int] = (),
) -> dict[int, TaskMessage]:
    """
    Wrap each chunk in a task message.

    fail_tasks    - task ids that raise an injected error on their first
                    attempt (a transient fault: the retry succeeds).
    invalid_tasks - task ids whose payload is replaced by invalid data
                    (a permanent fault: every retry fails too).
    """
    fail_set = set(fail_tasks)
    invalid_set = set(invalid_tasks)
    tasks: dict[int, TaskMessage] = {}
    for task_id, chunk in enumerate(chunks):
        tasks[task_id] = {
            "task_id": task_id,
            "attempt": 0,
            "text": None if task_id in invalid_set else chunk,
            "simulate_failure": task_id in fail_set,
        }
    return tasks


def _receive(comm: MPI.Comm, source: int) -> tuple[int, int, Any]:
    """Blocking receive of one reply; returns (tag, source_rank, message)."""
    status = MPI.Status()
    message: Any = comm.recv(source=source, tag=MPI.ANY_TAG, status=status)
    return status.Get_tag(), status.Get_source(), message


def run_static(
    comm: MPI.Comm,
    state: JobState,
    workers: Sequence[int],
) -> None:
    """
    Static strategy: task i -> worker i. Work proceeds in rounds; each round
    sends at most ONE task per worker, then receives one reply from each of
    those workers in rank order. Failed tasks are moved to a *different*
    worker in the next round (reassignment).
    """
    # Round 1: task i goes to workers[i].
    round_assignments: list[tuple[int, TaskMessage]] = [
        (workers[i], task) for i, task in state.tasks.items()
    ]
    round_number = 1
    retry_queue: list[tuple[int, TaskMessage]] = []  # (worker that failed, task)

    while round_assignments:
        state.log(f"round {round_number}: sending {len(round_assignments)} task(s)")
        for worker, task in round_assignments:
            comm.send(task, dest=worker, tag=TAG_TASK)

        for worker, task in round_assignments:
            tag, _, message = _receive(comm, source=worker)
            if tag == TAG_RESULT:
                state.record_result(message)
            elif tag == TAG_ERROR:
                retry = state.record_error(message)
                if retry is not None:
                    retry_queue.append((worker, retry))

        # Reassign each retried task to the next worker (wrapping around),
        # keeping the "one task per worker per round" rule.
        round_assignments = []
        busy: set[int] = set()
        still_waiting: list[tuple[int, TaskMessage]] = []
        for failed_worker, task in retry_queue:
            start = workers.index(failed_worker)
            for offset in range(1, len(workers) + 1):
                candidate = workers[(start + offset) % len(workers)]
                if candidate not in busy:
                    busy.add(candidate)
                    round_assignments.append((candidate, task))
                    state.log(f"reassigning task {task['task_id']} "
                              f"from worker {failed_worker} to worker {candidate}")
                    break
            else:
                # More retries than workers this round -> handled next round.
                still_waiting.append((failed_worker, task))
        retry_queue = still_waiting
        round_number += 1


def run_dynamic(
    comm: MPI.Comm,
    state: JobState,
    workers: Sequence[int],
) -> None:
    """
    Dynamic strategy: a task queue. Every worker starts with one task; as soon
    as a worker replies, it is handed the next task in the queue. Failed tasks
    are put back at the END of the queue, so usually another worker picks them up.
    """
    queue: deque[TaskMessage] = deque(state.tasks[i] for i in sorted(state.tasks))
    outstanding = 0  # tasks sent but not yet answered

    # Give each worker its first task.
    for worker in workers:
        if not queue:
            break
        comm.send(queue.popleft(), dest=worker, tag=TAG_TASK)
        outstanding += 1

    while outstanding > 0:
        # Whichever worker finishes first is served first.
        tag, worker, message = _receive(comm, source=MPI.ANY_SOURCE)
        outstanding -= 1
        if tag == TAG_RESULT:
            state.record_result(message)
        elif tag == TAG_ERROR:
            retry = state.record_error(message)
            if retry is not None:
                queue.append(retry)
        # That worker is now idle: give it more work if any is left.
        if queue:
            comm.send(queue.popleft(), dest=worker, tag=TAG_TASK)
            outstanding += 1


def run_coordinator_only(state: JobState) -> None:
    """
    Fallback for `mpiexec -n 1`: there are no workers, so rank 0 performs the
    map phase itself instead of trying to talk to non-existent processes.
    """
    for task_id, task in state.tasks.items():
        start = now()
        try:
            counts = map_chunk(task["text"])
        except Exception as error:
            state.failed_tasks[task_id] = f"{type(error).__name__}: {error}"
            state.error_log.append(f"task {task_id} failed locally: {error}")
            print(f"  [coordinator] ERROR: task {task_id} failed locally: {error}")
            continue
        state.record_result({
            "task_id": task_id,
            "worker": 0,
            "counts": dict(counts),
            "compute_time": now() - start,
        })


def run_mapreduce_job(
    comm: MPI.Comm,
    text: str,
    strategy: Strategy = "static",
    chunks_per_worker: int = 4,
    max_retries: int = 2,
    fail_tasks: Iterable[int] = (),
    invalid_tasks: Iterable[int] = (),
    verbose: bool = True,
) -> tuple[WordCounts, JobStats]:
    """
    Run one complete MapReduce word-count job on rank 0.

    Returns (final_counts, stats) where stats holds the timing breakdown.
    Workers stay alive afterwards (so repeated jobs can be timed); call
    terminate_workers() when everything is finished.
    """
    size: int = comm.Get_size()
    workers: list[int] = list(range(1, size))
    job_start = now()

    # ---- 1. PARTITION ---------------------------------------------------
    t0 = now()
    if not workers:
        num_chunks = 1
    elif strategy == "dynamic":
        num_chunks = len(workers) * chunks_per_worker
    else:
        num_chunks = len(workers)
    chunks = split_text(text, num_chunks)
    tasks = make_tasks(chunks, fail_tasks, invalid_tasks)
    state = JobState(tasks, max_retries, verbose)
    partition_time = now() - t0
    state.log(f"partitioned {len(text):,} characters into {num_chunks} chunk(s) "
              f"for {len(workers)} worker(s) [{strategy}]")

    # ---- 2. MAP (distribute, compute on workers, collect) ----------------
    t0 = now()
    if not workers:
        state.log("only 1 MPI process: running in coordinator-only mode")
        run_coordinator_only(state)
    elif strategy == "dynamic":
        run_dynamic(comm, state, workers)
    else:
        run_static(comm, state, workers)
    map_phase_time = now() - t0

    # ---- 3. SHUFFLE / GROUP --------------------------------------------
    t0 = now()
    # Iterate in task order so the grouping is deterministic.
    grouped = shuffle_and_group(state.results[i] for i in sorted(state.results))
    shuffle_time = now() - t0

    # ---- 4. REDUCE -------------------------------------------------------
    t0 = now()
    final_counts = reduce_all(grouped)
    reduce_time = now() - t0

    total_time = now() - job_start

    # The map phase wall time contains the workers' computation PLUS message
    # passing, pickling and waiting. The busiest worker's compute time is the
    # critical path of computation; everything else is communication overhead.
    max_compute = max(state.compute_per_worker.values(), default=0.0)
    reported_strategy: ReportedStrategy = strategy if workers else "coordinator-only"
    stats: JobStats = {
        "processes": size,
        "workers": len(workers),
        "strategy": reported_strategy,
        "num_tasks": num_chunks,
        "partition_time": partition_time,
        "map_phase_time": map_phase_time,
        "compute_time": max_compute,
        "total_compute_time": sum(state.compute_per_worker.values()),
        "communication_time": max(map_phase_time - max_compute, 0.0),
        "shuffle_time": shuffle_time,
        "reduce_time": reduce_time,
        "total_time": total_time,
        "retries": state.retries,
        "failed_tasks": dict(state.failed_tasks),
        "errors": list(state.error_log),
        "compute_per_worker": dict(state.compute_per_worker),
    }
    return final_counts, stats


def terminate_workers(comm: MPI.Comm) -> None:
    """Tell every worker to leave its loop. Must be called exactly once."""
    for worker in range(1, comm.Get_size()):
        comm.send(None, dest=worker, tag=TAG_TERMINATE)
