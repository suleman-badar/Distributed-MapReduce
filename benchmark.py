"""
benchmark.py - Performance evaluation: sequential vs distributed.

For every dataset:
  1. Measure the sequential baseline Tseq (averaged over --repeats runs).
  2. For every process count p, launch
         mpiexec -n p python main.py --mode distributed ... --json-out <tmp>
     The MPI program repeats the job --repeats times *inside one MPI session*
     (so MPI start-up cost is not counted) and writes its averaged timings.
  3. Compute speedup S(p) = Tseq / Tp and efficiency E(p) = S(p) / p.

All rows are saved to a CSV file and the graphs are drawn from that CSV.
Nothing is hard-coded: every number comes from an actual run.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Sequence
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from typing import TYPE_CHECKING, Any, Literal, Optional, TypedDict

from protocol import RunSummary
from sequential import sequential_word_count
from utils import format_bytes, print_heading, print_table, read_text_file

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

PROJECT_DIR: str = os.path.dirname(os.path.abspath(__file__))

CSV_COLUMNS: list[str] = [
    "dataset", "size_bytes", "num_words", "unique_words", "processes", "workers",
    "strategy", "repeats", "sequential_time", "distributed_time",
    "partition_time", "compute_time", "communication_time", "shuffle_time",
    "reduce_time", "speedup", "efficiency", "correct",
]

MetricKey = Literal["speedup", "efficiency"]
PhaseKey = Literal[
    "partition_time",
    "compute_time",
    "communication_time",
    "shuffle_time",
    "reduce_time",
]


class BenchmarkRow(TypedDict):
    """One row of `results/benchmark_results*.csv`."""

    dataset: str
    size_bytes: int
    num_words: int
    unique_words: int
    processes: int
    workers: int
    strategy: str
    repeats: int
    sequential_time: float
    distributed_time: float
    partition_time: float
    compute_time: float
    communication_time: float
    shuffle_time: float
    reduce_time: float
    speedup: float
    efficiency: float
    correct: bool


def find_mpiexec(explicit: Optional[str] = None) -> str:
    """Prefer the mpiexec next to this Python (virtualenv), then the PATH."""
    if explicit:
        return explicit
    beside_python = os.path.join(os.path.dirname(sys.executable), "mpiexec")
    if os.path.exists(beside_python):
        return beside_python
    found = shutil.which("mpiexec") or shutil.which("mpirun")
    if not found:
        raise RuntimeError("mpiexec not found. Install Open MPI or MPICH first "
                           "(see README.md) or pass --mpiexec /path/to/mpiexec.")
    return found


def run_distributed_once(
    mpiexec: str,
    processes: int,
    dataset: str,
    args: argparse.Namespace,
) -> RunSummary:
    """Launch one MPI job and return the statistics it wrote to JSON."""
    handle, json_path = tempfile.mkstemp(suffix=".json")
    os.close(handle)
    command = [
        mpiexec, "-n", str(processes), sys.executable,
        os.path.join(PROJECT_DIR, "main.py"),
        "--mode", "distributed", "--input", dataset,
        "--repeats", str(args.repeats), "--baseline-repeats", "1",
        "--strategy", args.strategy,
        "--chunks-per-worker", str(args.chunks_per_worker),
        "--quiet", "--json-out", json_path,
    ]
    try:
        completed = subprocess.run(command, capture_output=True, text=True)
        if completed.returncode not in (0, 2):  # 2 = validation mismatch
            raise RuntimeError(
                f"MPI run failed (p={processes}, {dataset}):\n{completed.stderr}")
        with open(json_path, encoding="utf-8") as json_file:
            summary: RunSummary = json.load(json_file)
            return summary
    finally:
        os.remove(json_path)


def run_benchmark(args: argparse.Namespace) -> int:
    mpiexec = find_mpiexec(args.mpiexec)
    cpu_count = os.cpu_count() or 1
    rows: list[BenchmarkRow] = []

    print_heading("Benchmark")
    print(f"  mpiexec    : {mpiexec}")
    print(f"  CPU cores  : {cpu_count}")
    print(f"  Processes  : {args.procs}")
    print(f"  Repeats    : {args.repeats}")
    print(f"  Strategy   : {args.strategy}")

    for dataset in args.datasets:
        text = read_text_file(dataset)
        size_bytes = len(text.encode("utf-8"))

        # ---- Sequential baseline ----------------------------------------
        times: list[float] = []
        seq_counts: dict[str, int] = {}
        for _ in range(args.repeats):
            seq_counts, elapsed = sequential_word_count(text)
            times.append(elapsed)
        seq_time = sum(times) / len(times)
        print(f"\n  {dataset} ({format_bytes(size_bytes)}): "
              f"sequential = {seq_time:.4f} s")

        # ---- Distributed runs -------------------------------------------
        for processes in args.procs:
            if processes > cpu_count:
                print(f"    p={processes}: skipped (only {cpu_count} CPU cores)")
                continue
            stats = run_distributed_once(mpiexec, processes, dataset, args)
            tp = stats["total_time"]
            speedup = seq_time / tp if tp > 0 else 0.0
            row: BenchmarkRow = {
                "dataset": os.path.basename(dataset),
                "size_bytes": size_bytes,
                "num_words": sum(seq_counts.values()),
                "unique_words": len(seq_counts),
                "processes": processes,
                "workers": stats["workers"],
                "strategy": stats["strategy"],
                "repeats": args.repeats,
                "sequential_time": seq_time,
                "distributed_time": tp,
                "partition_time": stats["partition_time"],
                "compute_time": stats["compute_time"],
                "communication_time": stats["communication_time"],
                "shuffle_time": stats["shuffle_time"],
                "reduce_time": stats["reduce_time"],
                "speedup": speedup,
                "efficiency": speedup / processes,
                "correct": bool(stats["correct"]),
            }
            rows.append(row)
            print(f"    p={processes}: Tp = {tp:.4f} s  S = {speedup:.2f}  "
                  f"E = {speedup / processes:.2f}  correct = {stats['correct']}")

    if not rows:
        print("No benchmark results were produced.")
        return 1

    save_csv(rows, args.results)
    print_summary(rows)
    print(f"\n  Results saved to {args.results}")
    plot_results(args.results, args.graphs)
    return 0 if all(r["correct"] for r in rows) else 2


def save_csv(rows: Sequence[BenchmarkRow], path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v)
                             for k, v in row.items()})


def load_csv(path: str) -> list[BenchmarkRow]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Benchmark results not found: {path} "
                                "(run --mode benchmark first)")
    rows: list[BenchmarkRow] = []
    with open(path, newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            rows.append({
                "dataset": raw["dataset"],
                "size_bytes": int(float(raw["size_bytes"])),
                "num_words": int(float(raw["num_words"])),
                "unique_words": int(float(raw["unique_words"])),
                "processes": int(float(raw["processes"])),
                "workers": int(float(raw["workers"])),
                "strategy": raw["strategy"],
                "repeats": int(float(raw["repeats"])),
                "sequential_time": float(raw["sequential_time"]),
                "distributed_time": float(raw["distributed_time"]),
                "partition_time": float(raw["partition_time"]),
                "compute_time": float(raw["compute_time"]),
                "communication_time": float(raw["communication_time"]),
                "shuffle_time": float(raw["shuffle_time"]),
                "reduce_time": float(raw["reduce_time"]),
                "speedup": float(raw["speedup"]),
                "efficiency": float(raw["efficiency"]),
                "correct": raw["correct"].strip().lower() == "true",
            })
    return rows


def print_summary(rows: Sequence[BenchmarkRow]) -> None:
    print_heading("Benchmark Summary")
    table: list[tuple[object, ...]] = []
    for r in rows:
        table.append((
            r["dataset"], f"{r['num_words']:,}", r["processes"],
            f"{r['sequential_time']:.4f}", f"{r['distributed_time']:.4f}",
            f"{r['compute_time']:.4f}", f"{r['communication_time']:.4f}",
            f"{r['shuffle_time'] + r['reduce_time']:.4f}",
            f"{r['speedup']:.2f}", f"{r['efficiency']:.2f}",
            "yes" if r["correct"] else "NO",
        ))
    print_table(["Dataset", "Words", "p", "Tseq (s)", "Tp (s)", "Compute",
                 "Comm.", "Shuf+Red", "Speedup", "Effic.", "Correct"], table)


# ---------------------------------------------------------------------------
# Graphs
# ---------------------------------------------------------------------------
# Fixed categorical colour order (colour-blind validated), one per series.
SERIES_COLORS: list[str] = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                            "#e87ba4", "#008300", "#6250d6", "#e34948"]
SURFACE: str = "#fcfcfb"
TEXT_PRIMARY: str = "#0b0b0b"
TEXT_SECONDARY: str = "#52514e"
GRID: str = "#e4e3df"
REFERENCE: str = "#8a8984"


def _style_axes(ax: Axes, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=12, loc="left", pad=10)
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY)
    ax.tick_params(colors=TEXT_SECONDARY)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def _new_figure(
    plt: Any,
    width: float = 8,
    height: float = 5,
) -> tuple[Figure, Axes]:
    fig, ax = plt.subplots(figsize=(width, height), facecolor=SURFACE)
    return fig, ax


def _save(fig: Figure, path: str) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    print(f"  Graph saved: {path}")


def plot_results(csv_path: str, graphs_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")  # no display needed
    import matplotlib.pyplot as plt

    rows = load_csv(csv_path)
    os.makedirs(graphs_dir, exist_ok=True)

    # Keep datasets in order of size so colours follow the dataset, not rank.
    datasets = sorted({r["dataset"] for r in rows},
                      key=lambda d: next(r["size_bytes"] for r in rows if r["dataset"] == d))
    by_dataset: dict[str, list[BenchmarkRow]] = {
        d: sorted((r for r in rows if r["dataset"] == d), key=lambda r: r["processes"])
        for d in datasets
    }
    all_procs = sorted({r["processes"] for r in rows})
    line: dict[str, Any] = dict(linewidth=2, marker="o", markersize=7,
                                markeredgecolor=SURFACE, markeredgewidth=1.5)
    print_heading("Generating Graphs")

    # 1. Execution time: one panel per dataset (scales differ a lot).
    fig, axes = plt.subplots(1, len(datasets), figsize=(5 * len(datasets), 4.5),
                             facecolor=SURFACE, squeeze=False)
    for i, dataset in enumerate(datasets):
        ax = axes[0][i]
        data = by_dataset[dataset]
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        ax.plot([r["processes"] for r in data], [r["distributed_time"] for r in data],
                color=color, label="Distributed (Tp)", **line)
        ax.axhline(data[0]["sequential_time"], color=REFERENCE, linestyle="--",
                   linewidth=1.5, label="Sequential (Tseq)")
        _style_axes(ax, dataset, "MPI processes (p)", "Time (s)")
        ax.set_xticks(all_procs)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, labelcolor=TEXT_SECONDARY)
    fig.suptitle("Execution time: sequential vs distributed", color=TEXT_PRIMARY,
                 x=0.01, ha="left", fontsize=13)
    _save(fig, os.path.join(graphs_dir, "execution_time.png"))
    plt.close(fig)

    # 2. Speedup and 3. Efficiency
    metric_specs: list[tuple[MetricKey, Callable[[int], float], str, str, str]] = [
        ("speedup", lambda p: float(p), "speedup.png", "Speedup S(p) = Tseq / Tp", "Speedup"),
        ("efficiency", lambda p: 1.0, "efficiency.png",
         "Efficiency E(p) = S(p) / p", "Efficiency"),
    ]
    for metric, ideal, filename, title, ylabel in metric_specs:
        fig, ax = _new_figure(plt)
        ax.plot(all_procs, [ideal(p) for p in all_procs], color=REFERENCE,
                linestyle="--", linewidth=1.5, label="Ideal")
        for i, dataset in enumerate(datasets):
            data = by_dataset[dataset]
            ax.plot([r["processes"] for r in data], [r[metric] for r in data],
                    color=SERIES_COLORS[i % len(SERIES_COLORS)], label=dataset, **line)
        _style_axes(ax, title, "MPI processes (p)", ylabel)
        ax.set_xticks(all_procs)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, labelcolor=TEXT_SECONDARY)
        _save(fig, os.path.join(graphs_dir, filename))
        plt.close(fig)

    # 4. Scalability: time vs dataset size, one line per process count.
    fig, ax = _new_figure(plt)
    seq_points = sorted({(r["num_words"], r["sequential_time"]) for r in rows})
    ax.plot([w for w, _ in seq_points], [t for _, t in seq_points], color=REFERENCE,
            linestyle="--", linewidth=1.5, marker="s", markersize=6, label="Sequential")
    for i, p in enumerate(all_procs):
        data = sorted((r for r in rows if r["processes"] == p), key=lambda r: r["num_words"])
        ax.plot([r["num_words"] for r in data], [r["distributed_time"] for r in data],
                color=SERIES_COLORS[i % len(SERIES_COLORS)], label=f"p = {p}", **line)
    ax.set_xscale("log")
    ax.set_yscale("log")
    _style_axes(ax, "Scalability: execution time vs dataset size",
                "Dataset size (words, log scale)", "Time (s, log scale)")
    ax.legend(frameon=False, labelcolor=TEXT_SECONDARY)
    _save(fig, os.path.join(graphs_dir, "scalability.png"))
    plt.close(fig)

    # 5. Overhead breakdown for the largest dataset (stacked bars).
    largest = datasets[-1]
    data = by_dataset[largest]
    phases: list[tuple[PhaseKey, str]] = [
        ("partition_time", "Partitioning"),
        ("compute_time", "Computation"),
        ("communication_time", "Communication / waiting"),
        ("shuffle_time", "Shuffle / group"),
        ("reduce_time", "Reduce"),
    ]
    fig, ax = _new_figure(plt, width=10)
    labels = [str(r["processes"]) for r in data]
    bottoms = [0.0] * len(data)
    for i, (key, name) in enumerate(phases):
        values = [r[key] for r in data]
        ax.bar(labels, values, bottom=bottoms, width=0.55, label=name,
               color=SERIES_COLORS[i], edgecolor=SURFACE, linewidth=2)
        bottoms = [b + v for b, v in zip(bottoms, values)]
    ax.axhline(data[0]["sequential_time"], color=REFERENCE, linestyle="--",
               linewidth=1.5, label="Sequential (Tseq)")
    _style_axes(ax, f"Where the time goes ({largest})", "MPI processes (p)", "Time (s)")
    ax.grid(False, axis="x")
    ax.legend(frameon=False, labelcolor=TEXT_SECONDARY, fontsize=9,
              loc="upper left", bbox_to_anchor=(1.01, 1.0))
    _save(fig, os.path.join(graphs_dir, "time_breakdown.png"))
    plt.close(fig)
