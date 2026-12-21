"""
protocol.py - The message protocol and typed contracts shared across modules.

Every MPI message carries an explicit tag that tells the receiver what kind
of message it is. Both sides import these constants and TypedDict schemas, so
they always agree.

    Coordinator (rank 0)                       Worker (rank >= 1)
    --------------------                       ------------------
    send(task,       tag=TAG_TASK)      --->   recv(...)
                                               map_chunk(task["text"])
    recv(...)                           <---   send(result, tag=TAG_RESULT)
                                          or   send(error,  tag=TAG_ERROR)
    ... more tasks / retries ...
    send(None,       tag=TAG_TERMINATE) --->   leave the worker loop

Message payloads are plain Python dictionaries (mpi4py pickles them) whose
keys and value types are defined by TaskMessage, ResultMessage and ErrorMessage.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Literal, Optional, TypedDict

COORDINATOR_RANK: int = 0


class MessageTag(IntEnum):
    """MPI tags identifying each message type in the coordinator-worker protocol."""

    TASK = 1        # coordinator -> worker : a chunk of text to map
    RESULT = 2      # worker -> coordinator : local word counts for that chunk
    ERROR = 3       # worker -> coordinator : the task failed (with a reason)
    TERMINATE = 4   # coordinator -> worker : no more work, exit the loop


# Module-level aliases kept for concise imports across coordinator and worker.
TAG_TASK: MessageTag = MessageTag.TASK
TAG_RESULT: MessageTag = MessageTag.RESULT
TAG_ERROR: MessageTag = MessageTag.ERROR
TAG_TERMINATE: MessageTag = MessageTag.TERMINATE

# Shared type aliases
WordCounts = dict[str, int]
Strategy = Literal["static", "dynamic"]
ReportedStrategy = Literal["static", "dynamic", "coordinator-only"]


class TaskMessage(TypedDict):
    """Payload sent with TAG_TASK from coordinator to worker."""

    task_id: int
    attempt: int
    text: Optional[str]         # None models a permanent fault (--invalid-task)
    simulate_failure: bool


class ResultMessage(TypedDict):
    """Payload sent with TAG_RESULT from worker to coordinator."""

    task_id: int
    worker: int
    counts: WordCounts
    compute_time: float


class ErrorMessage(TypedDict):
    """Payload sent with TAG_ERROR from worker to coordinator."""

    task_id: Optional[int]      # None if the worker received a malformed message
    worker: int
    error: str


class JobStats(TypedDict):
    """Timing, load-balancing and fault summary for a single MapReduce run."""

    processes: int
    workers: int
    strategy: ReportedStrategy
    num_tasks: int
    partition_time: float
    map_phase_time: float
    compute_time: float
    total_compute_time: float
    communication_time: float
    shuffle_time: float
    reduce_time: float
    total_time: float
    retries: int
    failed_tasks: dict[int, str]
    errors: list[str]
    compute_per_worker: dict[int, float]


class AveragedJobStats(JobStats):
    """JobStats averaged over one or more repetitions."""

    repeats: int


class RunSummary(TypedDict):
    """JSON-serializable summary emitted by `main.py --json-out`."""

    processes: int
    workers: int
    strategy: ReportedStrategy
    num_tasks: int
    partition_time: float
    map_phase_time: float
    compute_time: float
    total_compute_time: float
    communication_time: float
    shuffle_time: float
    reduce_time: float
    total_time: float
    retries: int
    failed_tasks: dict[int, str]
    errors: list[str]
    repeats: int
    input: str
    num_words: int
    unique_words: int
    sequential_time: Optional[float]
    correct: Optional[bool]
