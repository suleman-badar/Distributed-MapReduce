# Distributed MapReduce-Style Framework (Python + MPI)

A simplified MapReduce framework built from scratch with **Python 3** and
**mpi4py**. A large text dataset is split into partitions, processed in
parallel by separate MPI processes, and combined into one word-frequency
table. The result is checked against a sequential implementation, and both
are timed to measure speedup and efficiency.

No Hadoop, Spark, threads or `multiprocessing` are used. Every worker is a
real MPI process, and all data moves through MPI message passing.

> **Course deliverables:**
> 1. **Working implementation** — MPI coordinator–worker MapReduce + Presentation UI ([Quick Start](#quick-start--run-the-app-presentation-ui), Sections 1–9, 13–14).
> 2. **Performance evaluation** — Speedup, efficiency, and scalability vs. sequential baseline ([Section 12](#12-speedup-efficiency-and-how-time-is-measured), `results/`, `graphs/`).
> 3. **Course report** — Mapping to the three course textbooks ([Course Report: Mapping the Project to the Course Textbooks](#course-report-mapping-the-project-to-the-course-textbooks)).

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

---

## Course Report: Mapping the Project to the Course Textbooks

Every implementation claim below refers to source code in this repository.
No textbook PDFs or lecture notes are stored in the repository, so this report
names **concepts only**. It does not give chapter numbers, page numbers or
quotations. Status means: **Implemented** (the code does it), **Partial** (the
code shows part of the idea, with a stated limit) or **Not implemented**.

### 1. Project Overview

The project is a MapReduce-style **word-count** system written in Python 3
with **mpi4py**. One MPI process (rank 0) acts as the **coordinator**; all
other ranks are **workers**. The coordinator splits a text file into chunks,
sends them to the workers, collects their partial word counts, merges them and
produces one final word-frequency table. The result is checked against a
single-process baseline (`sequential.py`), and both are timed to compute
speedup and efficiency (`main.py`, `benchmark.py`). A small web dashboard
(`ui_server.py` + `ui/index.html`) starts MPI jobs from the browser, and a
`Dockerfile` packages everything.

It is a teaching implementation, not Hadoop: it has no distributed file
system, one reducer, and handles task errors but not process crashes.

### 2. Distributed MapReduce Architecture

**Model:** centralized coordinator–worker (master–worker), communicating only
by MPI point-to-point messages with four tags defined in `protocol.py`
(`TAG_TASK`, `TAG_RESULT`, `TAG_ERROR`, `TAG_TERMINATE`).

| Step | Runs on | Code | What happens |
|---|---|---|---|
| 1. Input | rank 0 | `utils.read_text_file` | Whole file is read into memory on the coordinator. |
| 2. Partition | rank 0 | `partitioner.split_text` | Text is cut into near-equal chunks; each cut moves to the next whitespace so no word is split. Static: 1 chunk per worker. Dynamic: `workers × chunks_per_worker` chunks. |
| 3. Distribute | rank 0 → workers | `coordinator.run_static` / `run_dynamic` | Each chunk is wrapped as a `TaskMessage` (`make_tasks`) and sent with `TAG_TASK`. |
| 4. Map + combine | workers | `worker.worker_loop` → `process_task` → `mapper.map_chunk` | Chunk is tokenized and counted locally with `Counter` (a combiner), so one small dictionary is returned instead of many `(word, 1)` pairs. |
| 5. Collect | workers → rank 0 | `JobState.record_result` / `record_error` | Reply is `TAG_RESULT` (counts) or `TAG_ERROR` (exception text). Failed tasks are retried. |
| 6. Shuffle / group | rank 0 | `reducer.shuffle_and_group` | Partial counts are grouped by word: `{apple: [2, 5]}`. |
| 7. Reduce | rank 0 | `reducer.reduce_all` | Each word's list is summed: `{apple: 7}`. |
| 8. Terminate | rank 0 → workers | `coordinator.terminate_workers` | `TAG_TERMINATE` ends every worker loop. |
| 9. Validate & measure | rank 0 | `utils.compare_counts`, `JobStats` | Result is compared with the sequential baseline; phase times are recorded. |

**Important for the viva — what the architecture does *not* contain:**
- No intermediate **sort** phase. Grouping uses a hash dictionary; sorting happens only when printing the top words (`utils.print_top_words`).
- No **key partitioning** across several reducers. There is exactly one reducer (rank 0).
- No **distributed storage** and no **data locality**: input text travels inside MPI messages.
- No **leader election**: rank 0 is always the coordinator.
- Benchmarks were run on **one multi-core machine**. The code uses MPI, which can run across hosts, but no multi-node setup (hostfile) is included or tested.

### 3. Mapping to Tanenbaum & van Steen – *Distributed Systems*

**3.1 Centralized system architecture (master–worker / client–server).**
*Theory:* a central component organizes work and others serve requests.
*Project:* `coordinator.py` (rank 0) owns all scheduling and state
(`JobState`); `worker.py` ranks only serve requests. The dashboard adds a real
HTTP client–server layer: the browser calls `POST /api/run` on `ui_server.py`,
which launches `mpiexec` and returns JSON. **Status: Implemented.**

**3.2 Message-oriented communication (MPI).**
*Theory:* processes exchange typed messages; the book discusses MPI as an
example of message-oriented (transient) communication.
*Project:* `protocol.py` defines message tags and `TypedDict` payloads;
`comm.send` / `comm.recv` are blocking point-to-point calls; the worker
uses the tag to decide what to do (`worker.worker_loop`). Messages are not
stored if the receiver is absent (transient). **Status: Implemented.**

**3.3 Coordination and synchronization.**
*Theory:* processes must agree on the order of actions and avoid deadlock.
*Project:* coordination is centralized. A strict ordering rule — the
coordinator never sends a worker a second task before receiving its reply —
prevents deadlock with blocking calls (`run_static`, `run_dynamic`). Shuffle
starts only after every map task has replied, which acts as an implicit
barrier between phases. Logical clocks, mutual exclusion and election are not
needed and not implemented. **Status: Partial (centralized coordination only).**

**3.4 Fault tolerance (failure models, recovery by redundancy in time).**
*Theory:* distinguish failure types; mask failures, e.g. by repeating work.
*Project:* a worker catches any exception in a task and reports it with
`TAG_ERROR`, so the worker keeps running (`worker.worker_loop`). The coordinator
retries up to `--max-retries` (`JobState.record_error`); in static mode the
retry is **reassigned to a different worker**, in dynamic mode it goes to the
back of the queue. Demos: `--simulate-failure` (transient fault) and
`--invalid-task` (permanent fault, reported as incomplete).
*Limits:* no timeouts or heartbeats, so a silent or crashed worker is not
detected; a crashed MPI process aborts the whole job; a coordinator error calls
`MPI.Abort`. **Status: Partial (task-level faults only).**

**3.5 Scalability.**
*Theory:* centralized components limit size scalability.
*Project:* rank 0 reads, partitions, shuffles and reduces alone. The measured
shuffle time on `large.txt` grows from 3.4 ms (p = 2) to 26.5 ms (p = 8,
static) and 130.5 ms (p = 8, dynamic) (`results/*.csv`).
**Status: Partial (scales to 7 workers on one machine; central bottleneck documented).**

**3.6 Distribution transparency.**
*Theory:* hide from users that work is spread over many processes.
*Project:* the user runs one command or clicks one button and receives one
result; partitioning and messaging are hidden. However, the user still chooses
the number of processes (`mpiexec -n`) and the strategy.
**Status: Partial.**

*Not covered:* replication and consistency, naming services, security.

### 4. Mapping to Hwang, Fox & Dongarra – *Distributed and Cloud Computing*

**4.1 MapReduce programming model.**
*Theory:* map produces intermediate key–value pairs, the runtime groups them
by key, and reduce merges each group; a combiner reduces data locally first.
*Project:* `mapper.map_chunk` (map + combiner), `reducer.shuffle_and_group`
(group), `reducer.reduce_word` / `reduce_all` (reduce).
**Status: Implemented for word count** (the map and reduce functions are
fixed; it is not a general API that accepts user-defined functions; one reducer).

**4.2 Parallel processing with message passing (MPI).**
*Theory:* clusters run SPMD programs that communicate with MPI.
*Project:* every rank runs the same `main.py`; `rank == 0` selects the
coordinator role, other ranks run `worker_loop` (SPMD style). Text is
data-parallel: independent chunks are processed at the same time.
**Status: Implemented on one multi-core machine; multi-node cluster not tested.**

**4.3 Performance metrics: speedup, efficiency, Amdahl's law.**
*Theory:* S(p) = Tseq / Tp, E(p) = S(p) / p; the serial part limits speedup.
*Project:* `main.print_distributed_report` computes both; `benchmark.py`
runs p = 1, 2, 4, 8 and plots `graphs/speedup.png`, `efficiency.png`,
`time_breakdown.png`. Measured on `large.txt` (static): S = 2.14, E = 0.27 at
p = 8. Serial parts are partitioning, shuffle and reduce on rank 0, plus the
coordinator not mapping (so p = 2 has only one worker). **Status: Implemented.**

**4.4 Task scheduling and load balancing.**
*Theory:* static assignment vs dynamic (work-queue) scheduling.
*Project:* `run_static` (chunk *i* → worker *i*) and `run_dynamic`
(task queue; first worker to reply, via `MPI.ANY_SOURCE`, gets the next
chunk). On `large.txt`, dynamic was better at p = 4 (1.63× vs 1.55×) but worse at
p = 8 (1.94× vs 2.14×) due to more messages and a heavier shuffle.
**Status: Implemented.**

**4.5 Data locality and distributed file systems (e.g. GFS/HDFS).**
*Theory:* move computation to where data is stored.
*Project:* not present. Rank 0 reads the whole file and ships text to workers
inside messages, so the dataset must fit in rank 0's RAM. Communication cost is
reduced only by the combiner (≈ 3–9 % of Tp on `large.txt`).
**Status: Not implemented.**

**4.6 Fault tolerance by task re-execution.**
*Theory:* the MapReduce master re-runs failed tasks on other workers.
*Project:* same idea as 3.4 — failed map tasks are re-executed, in static mode
on a different worker. No worker-health monitoring. **Status: Partial.**

**4.7 Virtualization for deployment.**
*Theory:* virtual machines/containers give portable, isolated environments.
*Project:* `Dockerfile` and `docker-compose.yml` package Python, MPICH and the
dashboard in one container. All MPI processes run inside that single container;
there is no multi-container or cloud deployment. **Status: Partial.**

### 5. Mapping to Kuzmiakova

> **Needs verification:** the exact title, edition and table of contents of the
> Kuzmiakova textbook are **not available in this repository**. The concepts
> below are general cloud/distributed-computing topics that this project
> clearly demonstrates. The team must check each one against the actual book
> (and add chapter references) before submission.

**5.1 Problem decomposition and data parallelism.** The word-count problem is
split into independent chunks that need no communication with each other
during the map phase (`partitioner.split_text`, `mapper.map_chunk`).
**Status: Implemented.**

**5.2 Big-data processing with the MapReduce paradigm.** Datasets of
5 MB (890,046 words) and 50 MB (8,900,124 words) are processed and validated
against the sequential result (`generate_datasets.py`, `utils.compare_counts`).
**Status: Partial** (moderate data size, single machine, no distributed storage).

**5.3 Resource heterogeneity and utilization.** Per-worker compute times are
recorded (`JobState.compute_per_worker`) and printed. On the test laptop the
busiest of 3 workers took 1.23 s instead of the ideal ≈ 0.67 s because of mixed
performance/efficiency cores; dynamic scheduling is the project's response.
**Status: Implemented (measured and partly balanced).**

**5.4 Reliability and error handling.** Task-level retry and reporting, clean
worker termination, handling of missing/empty input (`main.run_distributed_mode`).
**Status: Partial** (no crash recovery).

**5.5 Cloud-style service access.** The dashboard exposes the job as an HTTP
service (`/api/run`, `/api/info`, `/api/benchmarks`) and runs in a container.
It is not deployed on a cloud platform and has no elasticity.
**Status: Partial.**

### 6. Implementation-to-Theory Mapping Table

| Textbook | Concept | Project Implementation | Relevant File/Module | Implementation Status |
|---|---|---|---|---|
| Tanenbaum & van Steen | Centralized master–worker architecture | Rank 0 schedules and merges; ranks ≥ 1 only map | `coordinator.py`, `worker.py`, `main.py` | Implemented |
| Tanenbaum & van Steen | Client–server interaction | Browser → `POST /api/run` → server runs `mpiexec`, returns JSON | `ui_server.py`, `ui/index.html` | Implemented (local) |
| Tanenbaum & van Steen | Message-oriented communication (MPI) | Four tagged message types, typed payloads, blocking send/recv | `protocol.py`, `worker.py`, `coordinator.py` | Implemented |
| Tanenbaum & van Steen | Coordination / synchronization | Send-after-reply rule prevents deadlock; shuffle waits for all map replies | `coordinator.run_static`, `run_dynamic` | Partial |
| Tanenbaum & van Steen | Fault tolerance | `TAG_ERROR`, retry up to `max_retries`, reassignment; no crash detection | `worker.py`, `coordinator.JobState.record_error` | Partial |
| Tanenbaum & van Steen | Scalability limits of centralization | Single-node shuffle/reduce; shuffle time grows with p | `reducer.py`, `results/*.csv` | Partial |
| Tanenbaum & van Steen | Distribution transparency | One command / one click gives one result; user still picks p | `main.py`, `ui_server.py` | Partial |
| Hwang, Fox & Dongarra | MapReduce model with combiner | Map + local `Counter`, group by word, sum | `mapper.py`, `reducer.py` | Implemented (word count only, 1 reducer) |
| Hwang, Fox & Dongarra | Intermediate sort / key partitioning | Not present; hash grouping on one reducer | `reducer.shuffle_and_group` | Not implemented |
| Hwang, Fox & Dongarra | MPI / SPMD parallel processing | Same program on all ranks; role chosen by rank | `main.run_distributed_mode` | Implemented (one machine) |
| Hwang, Fox & Dongarra | Speedup, efficiency, Amdahl's law | S(p), E(p) computed, benchmarked and plotted | `main.py`, `benchmark.py`, `graphs/` | Implemented |
| Hwang, Fox & Dongarra | Static vs dynamic scheduling / load balancing | Fixed assignment vs work queue with `ANY_SOURCE` | `coordinator.run_static`, `run_dynamic` | Implemented |
| Hwang, Fox & Dongarra | Data locality / distributed file system | Rank 0 reads file and sends text in messages | `utils.read_text_file`, `coordinator.py` | Not implemented |
| Hwang, Fox & Dongarra | Task re-execution on failure | Failed task re-sent, on another worker in static mode | `coordinator.py` | Partial |
| Hwang, Fox & Dongarra | Virtualization / containers | Single Docker container with MPICH and dashboard | `Dockerfile`, `docker-compose.yml` | Partial |
| Kuzmiakova *(verify)* | Problem decomposition / data parallelism | Word-safe chunking into independent tasks | `partitioner.py`, `mapper.py` | Implemented |
| Kuzmiakova *(verify)* | Big-data processing | 5 MB / 50 MB datasets, validated vs sequential | `generate_datasets.py`, `utils.compare_counts` | Partial |
| Kuzmiakova *(verify)* | Resource heterogeneity & utilization | Per-worker compute time recorded; dynamic queue | `coordinator.JobState`, `main.py` | Implemented |
| Kuzmiakova *(verify)* | Reliability / error handling | Retry, reporting, clean termination, input checks | `worker.py`, `coordinator.py`, `main.py` | Partial |
| Kuzmiakova *(verify)* | Service-based / cloud-style access | HTTP API + container; no cloud deployment | `ui_server.py`, `Dockerfile` | Partial |

### 7. Conclusion

The project is a working, validated example of the **MapReduce model on a
coordinator–worker architecture with MPI message passing**. It clearly
demonstrates task decomposition, word-safe partitioning, map with a combiner,
grouping and reduction, static and dynamic scheduling, task-level fault
handling, and measured speedup and efficiency. Its main gaps, compared with
the textbook systems, are the **centralized shuffle/reduce on rank 0**, **no
distributed storage or data locality**, **no intermediate sort or multiple
reducers**, and **no recovery from process crashes**. The measured results
match theory: speedup is limited by the serial work on rank 0 (Amdahl's law),
and communication stays small because of the local combiner. Natural next
steps would be hash-partitioned parallel reducers and failure detection with
timeouts.
