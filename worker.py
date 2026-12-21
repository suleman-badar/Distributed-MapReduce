"""
worker.py - Code executed by every MPI rank except rank 0.

A worker sits in a loop:
  1. Block until a message arrives from the coordinator.
  2. TAG_TASK      -> run the map phase on the chunk, send back local counts.
  3. TAG_TERMINATE -> leave the loop (so no worker waits forever).

Any exception raised while processing a task is caught and reported to the
coordinator with TAG_ERROR, so one bad task never kills the whole MPI job.
"""

from __future__ import annotations

from typing import Any

from mpi4py import MPI

from mapper import map_chunk
from protocol import (
    COORDINATOR_RANK,
    ErrorMessage,
    ResultMessage,
    TAG_ERROR,
    TAG_RESULT,
    TAG_TASK,
    TAG_TERMINATE,
    TaskMessage,
)
from utils import now


class SimulatedWorkerError(Exception):
    """A deliberately injected failure, used to demonstrate fault handling."""


def process_task(task: TaskMessage, rank: int) -> ResultMessage:
    """Run the map phase for one task and build the result message."""
    if not isinstance(task, dict) or "task_id" not in task:
        raise ValueError("malformed task message")
    if task.get("simulate_failure"):
        raise SimulatedWorkerError(
            f"injected failure on task {task['task_id']} (attempt {task['attempt']})"
        )

    start = now()
    local_counts = map_chunk(task.get("text"))   # MAP + local combine
    compute_time = now() - start

    return {
        "task_id": task["task_id"],
        "worker": rank,
        "counts": dict(local_counts),
        "compute_time": compute_time,
    }


def worker_loop(comm: MPI.Comm) -> None:
    """Main loop of a worker process. Returns when TAG_TERMINATE arrives."""
    rank: int = comm.Get_rank()
    status = MPI.Status()

    while True:
        # Blocking receive: wait for the next instruction from the coordinator.
        message: Any = comm.recv(source=COORDINATOR_RANK, tag=MPI.ANY_TAG, status=status)
        tag: int = status.Get_tag()

        if tag == TAG_TERMINATE:
            break

        if tag != TAG_TASK:
            # Unknown message type: report it instead of silently ignoring it.
            unexpected_error: ErrorMessage = {
                "task_id": None,
                "worker": rank,
                "error": f"unexpected tag {tag}",
            }
            comm.send(unexpected_error, dest=COORDINATOR_RANK, tag=TAG_ERROR)
            continue

        try:
            result: ResultMessage = process_task(message, rank)
        except Exception as error:  # task-level fault: report, keep running
            task_id = message.get("task_id") if isinstance(message, dict) else None
            task_error: ErrorMessage = {
                "task_id": task_id,
                "worker": rank,
                "error": f"{type(error).__name__}: {error}",
            }
            comm.send(task_error, dest=COORDINATOR_RANK, tag=TAG_ERROR)
            continue

        # Blocking send of the intermediate (word -> count) dictionary.
        comm.send(result, dest=COORDINATOR_RANK, tag=TAG_RESULT)
