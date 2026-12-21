"""
main.py - Command-line interface for the Distributed MapReduce-Style Framework.

Examples
--------
  # Sequential baseline (no MPI needed)
  python main.py --mode sequential --input datasets/small.txt

  # Distributed MapReduce with 1 coordinator + 3 workers
  mpiexec -n 4 python main.py --mode distributed --input datasets/medium.txt

  # Full benchmark (launches mpiexec itself for 1, 2, 4, 8 processes)
  python main.py --mode benchmark

  # Re-draw graphs from an existing CSV
  python main.py --mode plot

The number of MPI processes is chosen with `mpiexec -n <p>`.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import sys
import traceback
from typing import Optional

from protocol import AveragedJobStats, JobStats, RunSummary
from utils import (
    CountMismatch,
    DatasetError,
    compare_counts,
    format_bytes,
    format_seconds,
    print_heading,
    print_table,
    print_top_words,
    print_validation,
    read_text_file,
)


def parse_id_list(value: str) -> set[int]:
    """Turn '0,2,5' into {0, 2, 5}."""
    if not value:
        return set()
    try:
        return {int(part) for part in value.split(",") if part.strip()}
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated task ids, got '{value}'")


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Distributed MapReduce-style word count with Python and MPI.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--mode", required=True,
                        choices=["sequential", "distributed", "benchmark", "plot"],
                        help="what to run")
    parser.add_argument("--input", default="datasets/small.txt",
                        help="input text dataset")
    parser.add_argument("--top", type=int, default=10,
                        help="number of most frequent words to display (0 = all)")
    parser.add_argument("--repeats", type=positive_int, default=1,
                        help="repetitions to average the execution time over")

    group = parser.add_argument_group("distributed options")
    group.add_argument("--strategy", choices=["static", "dynamic"], default="static",
                       help="static = one chunk per worker; dynamic = task queue")
    group.add_argument("--chunks-per-worker", type=positive_int, default=4,
                       help="chunks per worker for the dynamic strategy")
    group.add_argument("--max-retries", type=int, default=2,
                       help="how often a failed task is retried/reassigned")
    group.add_argument("--simulate-failure", type=parse_id_list, default=set(),
                       metavar="IDS",
                       help="task ids that fail once (transient fault), e.g. 0,2")
    group.add_argument("--invalid-task", type=parse_id_list, default=set(),
                       metavar="IDS",
                       help="task ids sent with invalid data (permanent fault)")
    group.add_argument("--no-validate", action="store_true",
                       help="skip the comparison against the sequential result")
    group.add_argument("--baseline-repeats", type=positive_int, default=None,
                       help="repetitions of the sequential baseline (default: --repeats)")
    group.add_argument("--quiet", action="store_true",
                       help="print only the summary (used by the benchmark)")
    group.add_argument("--json-out", default=None,
                       help="write the averaged statistics to this JSON file")

    group = parser.add_argument_group("benchmark options")
    group.add_argument("--datasets", nargs="+",
                       default=["datasets/small.txt", "datasets/medium.txt",
                                "datasets/large.txt"],
                       help="datasets to benchmark")
    group.add_argument("--procs", nargs="+", type=positive_int, default=[1, 2, 4, 8],
                       help="MPI process counts to benchmark")
    group.add_argument("--results", default="results/benchmark_results.csv",
                       help="benchmark CSV file")
    group.add_argument("--graphs", default="graphs", help="directory for graphs")
    group.add_argument("--mpiexec", default=None, help="path to mpiexec")
    return parser


# ---------------------------------------------------------------------------
# Sequential mode
# ---------------------------------------------------------------------------
def run_sequential_mode(args: argparse.Namespace) -> int:
    from sequential import sequential_word_count

    text = read_text_file(args.input)
    print_heading("Sequential Word Count")
    print(f"  Input file : {args.input} ({format_bytes(len(text.encode('utf-8')))})")

    times: list[float] = []
    counts: dict[str, int] = {}
    for _ in range(args.repeats):
        counts, elapsed = sequential_word_count(text)
        times.append(elapsed)
    average = sum(times) / len(times)

    print(f"  Repetitions: {args.repeats}")
    print(f"  Execution time (average): {format_seconds(average)}")
    print_top_words(counts, args.top if args.top > 0 else len(counts))
    return 0


# ---------------------------------------------------------------------------
# Distributed mode (must be started with mpiexec)
# ---------------------------------------------------------------------------
def average_stats(all_stats: Sequence[JobStats]) -> AveragedJobStats:
    """Average the numeric timing fields over all repetitions."""
    first = all_stats[0]
    count = len(all_stats)
    return {
        "processes": first["processes"],
        "workers": first["workers"],
        "strategy": first["strategy"],
        "num_tasks": first["num_tasks"],
        "partition_time": sum(s["partition_time"] for s in all_stats) / count,
        "map_phase_time": sum(s["map_phase_time"] for s in all_stats) / count,
        "compute_time": sum(s["compute_time"] for s in all_stats) / count,
        "total_compute_time": sum(s["total_compute_time"] for s in all_stats) / count,
        "communication_time": sum(s["communication_time"] for s in all_stats) / count,
        "shuffle_time": sum(s["shuffle_time"] for s in all_stats) / count,
        "reduce_time": sum(s["reduce_time"] for s in all_stats) / count,
        "total_time": sum(s["total_time"] for s in all_stats) / count,
        "retries": first["retries"],
        "failed_tasks": first["failed_tasks"],
        "errors": first["errors"],
        "compute_per_worker": first["compute_per_worker"],
        "repeats": count,
    }


def run_distributed_mode(args: argparse.Namespace) -> int:
    from mpi4py import MPI

    from coordinator import run_mapreduce_job, terminate_workers
    from worker import worker_loop

    comm = MPI.COMM_WORLD
    rank: int = comm.Get_rank()
    size: int = comm.Get_size()

    # ---- Workers: just serve tasks until told to stop ---------------------
    if rank != 0:
        worker_loop(comm)
        return 0

    # ---- Coordinator --------------------------------------------------------
    try:
        text = read_text_file(args.input)
    except DatasetError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        terminate_workers(comm)          # never leave workers waiting
        return 1

    if not args.quiet:
        print_heading("Distributed MapReduce Word Count")
        print(f"  Input file    : {args.input} ({format_bytes(len(text.encode('utf-8')))})")
        print(f"  MPI processes : {size} (1 coordinator + {size - 1} worker(s))")
        print(f"  Strategy      : {args.strategy if size > 1 else 'coordinator-only'}")
        print(f"  Repetitions   : {args.repeats}")
        print()

    try:
        all_stats: list[JobStats] = []
        counts: dict[str, int] = {}
        for repeat in range(args.repeats):
            counts, run_stats = run_mapreduce_job(
                comm, text,
                strategy=args.strategy,
                chunks_per_worker=args.chunks_per_worker,
                max_retries=args.max_retries,
                fail_tasks=args.simulate_failure,
                invalid_tasks=args.invalid_task,
                verbose=(repeat == 0 and not args.quiet),
            )
            all_stats.append(run_stats)
        terminate_workers(comm)
    except Exception:
        # An unexpected coordinator crash: workers may be blocked in a send,
        # so a clean shutdown is impossible. Abort the whole MPI job instead
        # of hanging forever.
        traceback.print_exc()
        comm.Abort(1)
        return 1

    stats = average_stats(all_stats)

    # ---- Sequential baseline (for validation and speedup) ---------------
    seq_time: Optional[float] = None
    mismatches: Optional[list[CountMismatch]] = None
    if not args.no_validate:
        from sequential import sequential_word_count
        baseline_repeats: int = args.baseline_repeats or args.repeats
        seq_times: list[float] = []
        seq_counts: dict[str, int] = {}
        for _ in range(baseline_repeats):
            seq_counts, elapsed = sequential_word_count(text)
            seq_times.append(elapsed)
        seq_time = sum(seq_times) / len(seq_times)
        mismatches = compare_counts(seq_counts, counts)

    print_distributed_report(args, stats, seq_time, mismatches, counts)

    if args.json_out:
        summary: RunSummary = {
            "processes": stats["processes"],
            "workers": stats["workers"],
            "strategy": stats["strategy"],
            "num_tasks": stats["num_tasks"],
            "partition_time": stats["partition_time"],
            "map_phase_time": stats["map_phase_time"],
            "compute_time": stats["compute_time"],
            "total_compute_time": stats["total_compute_time"],
            "communication_time": stats["communication_time"],
            "shuffle_time": stats["shuffle_time"],
            "reduce_time": stats["reduce_time"],
            "total_time": stats["total_time"],
            "retries": stats["retries"],
            "failed_tasks": stats["failed_tasks"],
            "errors": stats["errors"],
            "repeats": stats["repeats"],
            "input": args.input,
            "num_words": sum(counts.values()),
            "unique_words": len(counts),
            "sequential_time": seq_time,
            "correct": (mismatches == []) if mismatches is not None else None,
        }
        with open(args.json_out, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)

    if mismatches:
        return 2
    return 0


def print_distributed_report(
    args: argparse.Namespace,
    stats: AveragedJobStats,
    seq_time: Optional[float],
    mismatches: Optional[Sequence[CountMismatch]],
    counts: Mapping[str, int],
) -> None:
    print_heading("Execution Time Breakdown (average per run)")
    rows = [
        ("Partitioning", format_seconds(stats["partition_time"])),
        ("Map phase (wall time)", format_seconds(stats["map_phase_time"])),
        ("  - computation (busiest worker)", format_seconds(stats["compute_time"])),
        ("  - communication / waiting", format_seconds(stats["communication_time"])),
        ("Shuffle / group", format_seconds(stats["shuffle_time"])),
        ("Reduce", format_seconds(stats["reduce_time"])),
        ("TOTAL distributed time (Tp)", format_seconds(stats["total_time"])),
    ]
    print_table(["Phase", "Time"], rows)

    if stats.get("compute_per_worker") and not args.quiet:
        worker_rows = [(f"rank {w}", format_seconds(t))
                       for w, t in sorted(stats["compute_per_worker"].items())]
        print("\n  Computation time per worker (last run):")
        print_table(["Worker", "Map time"], worker_rows)

    print_heading("Fault Handling Summary")
    print(f"  Tasks: {stats['num_tasks']}   Retries: {stats['retries']}   "
          f"Permanently failed: {len(stats['failed_tasks'])}")
    for task_id, error in sorted(stats["failed_tasks"].items()):
        print(f"    - task {task_id}: {error}")
    if stats["failed_tasks"]:
        print("  WARNING: the result is INCOMPLETE because some tasks failed.")

    if seq_time is not None:
        p = stats["processes"]
        speedup = seq_time / stats["total_time"] if stats["total_time"] > 0 else 0.0
        print_heading("Performance")
        print_table(["Metric", "Value"], [
            ("Sequential time (Tseq)", format_seconds(seq_time)),
            (f"Distributed time (Tp), p={p}", format_seconds(stats["total_time"])),
            ("Speedup S(p) = Tseq / Tp", f"{speedup:.3f}"),
            ("Efficiency E(p) = S(p) / p", f"{speedup / p:.3f}"),
        ])
        if mismatches is not None:
            print_validation(mismatches)

    if not args.quiet:
        print_top_words(counts, args.top if args.top > 0 else len(counts))


# ---------------------------------------------------------------------------
def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.mode == "sequential":
            return run_sequential_mode(args)
        if args.mode == "distributed":
            return run_distributed_mode(args)
        if args.mode == "benchmark":
            from benchmark import run_benchmark
            return run_benchmark(args)
        if args.mode == "plot":
            from benchmark import plot_results
            plot_results(args.results, args.graphs)
            return 0
    except (DatasetError, FileNotFoundError, RuntimeError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
