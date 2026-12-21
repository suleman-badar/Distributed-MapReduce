# Distributed MapReduce-Style Framework (Python + MPI)

A simplified MapReduce framework built from scratch with **Python 3** and
**mpi4py**. A large text dataset is split into partitions, processed in
parallel by separate MPI processes, and combined into one word-frequency
table. The result is checked against a sequential implementation, and both
are timed to measure speedup and efficiency.

No Hadoop, Spark, threads or `multiprocessing` are used. Every worker is a
real MPI process, and all data moves through MPI message passing.

---

## Quick Start — Run the App (Presentation UI)

The easiest way to run and present this project is through the **Presentation Dashboard** (`http://127.0.0.1:8765`), where you can run distributed MPI jobs, test static vs. dynamic scheduling, trigger fault-tolerance demos, paste custom text, and view benchmark graphs directly from the browser.

### Option A: Run with Docker (Recommended — Zero Local MPI Setup)

Works identically on Windows, macOS, and Linux:

```bash
docker compose up --build
```

Or using plain Docker:

```bash
docker build -t distributed-mapreduce .
docker run --rm -p 8765:8765 distributed-mapreduce
```

Then open **http://127.0.0.1:8765** in your browser.

### Option B: Run Natively (Linux / macOS / Windows)

* **Linux (Ubuntu/Debian)**:
  ```bash
  sudo apt update && sudo apt install -y mpich libmpich-dev python3 python3-venv python3-dev
  python3 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  python ui_server.py
  ```

* **macOS**:
  ```bash
  brew install mpich python@3.12
  python3.12 -m venv .venv && source .venv/bin/activate
  pip install -r requirements.txt
  python ui_server.py
  ```

* **Windows (PowerShell)**:
  ```powershell
  winget install --id Python.Python.3.12 -s winget --accept-package-agreements --accept-source-agreements
  winget install --id Microsoft.msmpi -s winget --accept-package-agreements --accept-source-agreements
  py -3.12 -m venv .venv-win
  .\.venv-win\Scripts\pip.exe install -r requirements.txt
  $env:PATH = "C:\Program Files\Microsoft MPI\Bin;$env:PATH"
  .\.venv-win\Scripts\python.exe ui_server.py
  ```

Then open **http://127.0.0.1:8765** in your browser.

---

## 1. What the project does

1. Reads a text file (the *dataset*).
2. Counts how often each word occurs, in two ways:
   * **Sequentially**, on one process (the baseline).
   * **Distributed**, with one coordinator and N worker MPI processes, in
     MapReduce style.
3. Checks that both produce *exactly* the same dictionary.
4. Benchmarks both with 1, 2, 4 and 8 processes on datasets of increasing
   size, writes the results to CSV, and draws performance graphs.

## 2. What is MapReduce?

MapReduce is a programming model for processing large datasets on many
machines. The programmer writes two functions:

* **map(input chunk) → list of (key, value)**: for word count,
  `"apple banana apple"` → `(apple,1) (banana,1) (apple,1)`
* **reduce(key, list of values) → result**: `reduce("apple", [1, 1]) → 2`

The framework takes care of everything else: splitting the input, running
map tasks in parallel, moving the intermediate pairs so that equal keys end up
together (the **shuffle**), running reduce, and recovering from failed tasks.

## 3. Coordinator–worker architecture

```
                     ┌──────────────────────────────┐
                     │   Rank 0 : COORDINATOR       │
                     │ read file → partition text   │
                     │ shuffle/group → reduce       │
                     │ validate → report            │
                     └──┬──────────┬──────────┬─────┘
        TAG_TASK (chunk)│          │          │  ▲ TAG_RESULT (local counts)
                        ▼          ▼          ▼  │ TAG_ERROR  (failure)
                   ┌────────┐ ┌────────┐ ┌────────┐
                   │ Rank 1 │ │ Rank 2 │ │ Rank 3 │  ...  WORKERS
                   │  map   │ │  map   │ │  map   │       (map + local combine)
                   └────────┘ └────────┘ └────────┘
                        ▲ TAG_TERMINATE when all work is done
```

| Tag | Direction | Payload |
|---|---|---|
| `TAG_TASK` (1) | coordinator → worker | `{task_id, attempt, text, simulate_failure}` |
| `TAG_RESULT` (2) | worker → coordinator | `{task_id, worker, counts, compute_time}` |
| `TAG_ERROR` (3) | worker → coordinator | `{task_id, worker, error}` |
| `TAG_TERMINATE` (4) | coordinator → worker | `None`: the worker leaves its loop |

Only **blocking** `comm.send` / `comm.recv` are used. Deadlock is avoided by
one rule: *the coordinator never sends a worker a new task until it has
received that worker's reply to the previous one.* Workers always answer
every task (with a result or an error), so every send has a matching receive.
`TAG_TERMINATE` is always sent at the end, even when the input file is
missing, so no worker waits forever.

**Running with one process** (`mpiexec -n 1`): there are no workers, so the
coordinator runs the map step itself ("coordinator-only mode") and never
tries to message a rank that does not exist.

### Load balancing

| Strategy | Flag | How it works |
|---|---|---|
| **static** (default) | `--strategy static` | Text split into *(workers)* equal chunks; worker *i* gets chunk *i*. |
| **dynamic** | `--strategy dynamic` | Text split into *(workers × `--chunks-per-worker`)* smaller chunks in a queue. Whichever worker replies first gets the next chunk (`recv(source=ANY_SOURCE)`). |

## 4. Map, Shuffle and Reduce in this project

| Phase | Where | File | What happens |
|---|---|---|---|
| **Partition** | coordinator | `partitioner.py` | Split the text into roughly equal chunks. A boundary is moved forward to the next whitespace character, so **no word is ever split**. |
| **Map** | workers | `mapper.py` | `tokenize()` the chunk and count words **locally** (a *combiner*): `"apple banana apple"` → `{apple: 2, banana: 1}`. Each worker sends back one small dictionary instead of millions of `(word, 1)` pairs, which greatly reduces communication. |
| **Shuffle / group** | coordinator | `reducer.py` | Merge all intermediate dictionaries and group counts by word: `{apple: [2, 5], banana: [1]}`. |
| **Reduce** | coordinator | `reducer.py` | Sum each word's list: `{apple: 7, banana: 1}`. |

**Normalization rules** (`utils.tokenize`, shared by both implementations):
1. Curly apostrophes (`’`) become `'`.
2. Everything is lower-cased.
3. A word is a run of letters or digits, optionally joined by internal
   apostrophes (`don't`, `it's`). All other punctuation is discarded.

## 5. Project structure

```
distributed-mapreduce/
├── main.py               CLI entry point (sequential / distributed / benchmark / plot)
├── sequential.py         Single-process baseline word count
├── coordinator.py        Rank 0: partition, distribute, collect, retry, shuffle, reduce
├── worker.py             Ranks ≥ 1: receive task → map → send result / error
├── protocol.py           MPI message tags shared by coordinator and workers
├── mapper.py             Map phase (local word counting)
├── reducer.py            Shuffle/group and reduce phases
├── partitioner.py        Word-safe text splitting
├── benchmark.py          Benchmark driver, CSV output, Matplotlib graphs
├── utils.py              Tokenizer, file reading, validation, table printing
├── generate_datasets.py  Re-creates the sample datasets
├── datasets/             small.txt, medium.txt (5 MB), large.txt (50 MB), empty.txt
├── results/              benchmark_results.csv, benchmark_results_dynamic.csv
├── graphs/               execution_time, speedup, efficiency, scalability, time_breakdown
│   └── dynamic/          the same graphs for the dynamic strategy
├── tests/
│   └── test_word_count.py
├── requirements.txt
└── README.md
```

## 6. Installation

Requirements: Python 3.8+ and an MPI implementation (Open MPI or MPICH).

```bash
cd distributed-mapreduce
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 7. Installing MPI on Ubuntu

**Option A: system packages (recommended if you have sudo).** Install one of:

```bash
# Open MPI
sudo apt update
sudo apt install -y openmpi-bin libopenmpi-dev python3-dev python3-venv

# or MPICH
sudo apt install -y mpich libmpich-dev python3-dev python3-venv
```

Then `pip install mpi4py` (inside the virtualenv) compiles against it.

**Option B: no sudo.** MPICH is also published as a pip wheel. This is how
the project was developed and tested on Ubuntu with Python 3.14:

```bash
pip install mpich mpi4py     # puts mpiexec in .venv/bin/
```

If `python3 -m venv` complains that `ensurepip` is missing and you cannot
install `python3-venv`, use `python3 -m venv --without-pip .venv` and then
bootstrap pip with `curl -sSL https://bootstrap.pypa.io/get-pip.py | .venv/bin/python`.

Check that MPI works:

```bash
mpiexec -n 4 python -c "from mpi4py import MPI; print(MPI.COMM_WORLD.Get_rank())"
```

> **Open MPI note:** Open MPI refuses to start more processes than you have
> cores unless you add `--oversubscribe`, and it does not allow running as
> root without `--allow-run-as-root`.

## 8. Running the sequential implementation

```bash
python main.py --mode sequential --input datasets/small.txt
python main.py --mode sequential --input datasets/large.txt --top 20 --repeats 5
```

`--top 0` prints every word.

## 9. Running the distributed implementation

The number of MPI processes is set with `mpiexec -n <p>`: one coordinator
plus `p − 1` workers.

```bash
mpiexec -n 2 python main.py --mode distributed --input datasets/small.txt
mpiexec -n 4 python main.py --mode distributed --input datasets/medium.txt
mpiexec -n 8 python main.py --mode distributed --input datasets/large.txt

# dynamic task queue (load balancing)
mpiexec -n 8 python main.py --mode distributed --input datasets/large.txt --strategy dynamic

# single process: coordinator-only mode
mpiexec -n 1 python main.py --mode distributed --input datasets/small.txt
```

The output shows:
* a timing breakdown (partitioning, computation, communication, shuffle, reduce),
* computation time per worker,
* a fault-handling summary,
* Tseq, Tp, speedup and efficiency,
* the correctness validation result (and mismatched words if it fails),
* the top word frequencies.

| Option | Meaning |
|---|---|
| `--input FILE` | dataset to process |
| `--top N` | number of words to show (0 = all) |
| `--repeats N` | run the job N times and average the timings |
| `--strategy static\|dynamic` | load-balancing strategy |
| `--chunks-per-worker N` | chunk count for the dynamic strategy (default 4) |
| `--max-retries N` | retries per failed task (default 2) |
| `--simulate-failure 0,2` | make these tasks fail once (transient fault) |
| `--invalid-task 1` | send these tasks with invalid data (permanent fault) |
| `--no-validate` | skip the sequential comparison |

Exit codes: `0` success, `1` input error, `2` validation mismatch.

## 10. Running the benchmarks

The benchmark driver is started **without** `mpiexec`. It launches
`mpiexec -n p` itself for every process count:

```bash
python main.py --mode benchmark --repeats 5
python main.py --mode benchmark --repeats 5 --strategy dynamic \
    --results results/benchmark_results_dynamic.csv --graphs graphs/dynamic
# custom selection
python main.py --mode benchmark --datasets datasets/large.txt --procs 1 2 4 --repeats 3
```

For each dataset it measures Tseq (averaged over `--repeats`). For each `p` it
runs one MPI job that repeats the MapReduce job `--repeats` times *inside the
same MPI session*, so MPI start-up time is not counted. Process counts larger
than the number of CPU cores are skipped. Results go to
`results/benchmark_results.csv` with these columns:

`dataset, size_bytes, num_words, unique_words, processes, workers, strategy,
repeats, sequential_time, distributed_time, partition_time, compute_time,
communication_time, shuffle_time, reduce_time, speedup, efficiency, correct`

To regenerate the datasets (deterministic, fixed seed):

```bash
python generate_datasets.py                       # 5 MB and 50 MB
python generate_datasets.py --medium-mb 10 --large-mb 200
```

## 11. Generating the performance graphs

Graphs are produced automatically at the end of a benchmark. To redraw them
from an existing CSV:

```bash
python main.py --mode plot
python main.py --mode plot --results results/benchmark_results_dynamic.csv --graphs graphs/dynamic
```

| File | Shows |
|---|---|
| `graphs/execution_time.png` | Tp vs p for each dataset, with Tseq as a reference line |
| `graphs/speedup.png` | S(p) for each dataset vs the ideal S(p) = p |
| `graphs/efficiency.png` | E(p) for each dataset vs the ideal E(p) = 1 |
| `graphs/scalability.png` | execution time vs dataset size, one line per p (log–log) |
| `graphs/time_breakdown.png` | computation vs communication vs partition/shuffle/reduce |

## 12. Speedup, efficiency and how time is measured

```
Speedup     S(p) = Tseq / Tp
Efficiency  E(p) = S(p) / p
```

* **Tseq**: time of the sequential word count.
* **Tp**: total time of the distributed job with `p` MPI processes.
* **p**: the total number of MPI processes, *including the coordinator*.

Both timings start with the text already in memory, so disk reading is
excluded from both. Tp is split into:

| Component | Meaning |
|---|---|
| partition | splitting the text on rank 0 |
| computation | map time of the **busiest** worker (the critical path) |
| communication / waiting | map-phase wall time − computation: pickling, message transfer, load imbalance |
| shuffle / group, reduce | merging the intermediate dictionaries on rank 0 |

### Measured results (this machine)

Intel Core i7-1355U (2 performance cores + 8 efficiency cores, 12 threads),
MPICH 5.0.2, Python 3.14, static strategy, 5 repetitions each:

| Dataset | Words | p | Tseq (s) | Tp (s) | Speedup | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| medium (5 MB) | 890,046 | 1 | 0.196 | 0.199 | 0.99 | 0.99 |
| medium | | 2 | | 0.213 | 0.92 | 0.46 |
| medium | | 4 | | 0.138 | 1.42 | 0.36 |
| medium | | 8 | | 0.097 | 2.01 | 0.25 |
| large (50 MB) | 8,900,124 | 1 | 2.010 | 2.039 | 0.99 | 0.99 |
| large | | 2 | | 2.108 | 0.95 | 0.48 |
| large | | 4 | | 1.301 | 1.55 | 0.39 |
| large | | 8 | | 0.941 | 2.14 | 0.27 |

The full numbers (including `small.txt` and the dynamic strategy) are in
`results/`. Your numbers will differ: rerun the benchmark on your own machine.

**Interpretation:**
* **small.txt** (59 words) gets *slower* in parallel. Messaging costs
  microseconds, more than the work itself. Parallelism only pays off when there
  is enough work per message.
* **p = 2** gives no speedup by design: one process is the coordinator, so
  only one worker does the mapping (maximum E = 0.5). Speedup starts at p = 4.
* **Communication is cheap** (≈ 3–9 % of Tp for large.txt) thanks to the local
  combiner: each worker sends back only about 20,000 word counts, not millions
  of pairs.
* **The main limit is the hardware.** On this laptop CPU, extra workers land
  on slower efficiency cores and share memory bandwidth and the power budget,
  so with 3 workers the busiest worker took 1.23 s instead of the ideal
  2.0 / 3 ≈ 0.67 s. The dynamic strategy hands more chunks to faster cores. It
  helped slightly at p = 4 (1.63× vs 1.55×) but not at p = 8, where the extra
  messages and the serial shuffle/reduce on rank 0 cost more than it saves.
* The shuffle and reduce run serially on rank 0 and grow with the number of
  workers (Amdahl's law). Distributed reducers would be the next improvement.

## 13. Limitations and fault-handling behaviour

**What is handled (task-level faults):**
* A worker catches any exception while processing a task and reports it with
  `TAG_ERROR` instead of crashing. Invalid task data raises `InvalidTaskError`.
* The coordinator logs every error, then **retries** the task (up to
  `--max-retries`). In the static strategy the retry is **reassigned to a
  different worker**. In the dynamic strategy it goes to the back of the queue.
* A task that fails every attempt is reported as **permanently failed**. The
  result is marked incomplete and validation fails (exit code 2).
* Demonstrations:
  ```bash
  # transient fault: tasks 0 and 2 fail once, are reassigned, result is correct
  mpiexec -n 4 python main.py --mode distributed --input datasets/medium.txt --simulate-failure 0,2
  # permanent fault: task 5 always fails, is reported, validation shows the gap
  mpiexec -n 4 python main.py --mode distributed --input datasets/medium.txt --strategy dynamic --invalid-task 5
  ```
* Missing, non-regular and empty input files are handled. Workers are always
  terminated cleanly.

**What is *not* handled:**
* **Process crashes.** If an MPI rank dies (segfault, `kill -9`, node
  failure), standard MPI implementations abort the whole job. Surviving that
  needs fault-tolerant MPI extensions (ULFM), which this project does not use.
* An unexpected exception on the coordinator calls `MPI.Abort` rather than
  hanging.
* The whole dataset is read into memory on rank 0, so it must fit in RAM.
* The shuffle and reduce are centralized on rank 0, a scalability bottleneck
  for very large vocabularies or worker counts.

## 14. Running the tests

```bash
python -m pytest -v tests/
```

The 41 tests cover tokenization, map, shuffle, reduce, word-safe partitioning
(randomized), the known output of `small.txt`, the empty dataset, and **real
MPI runs** with 1, 2 and 4 processes (static and dynamic), a missing file,
transient-failure retry and permanent-failure reporting. MPI tests are skipped
automatically if `mpiexec` is not available.
