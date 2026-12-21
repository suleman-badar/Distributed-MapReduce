# Distributed MapReduce — 4-Member Code Exploration & Study Guide

This guide breaks down the **4 PDC Pillars** division of the project into an exact step-by-step exploration flow so every team member understands **every line** of their assigned files.

## Quick Ownership Table

| Pillar | Teammate | Files Owned |
| :--- | :--- | :--- |
| **1. Problem, Baseline & Data Pipeline** | *(fill in)* | [`utils.py`](utils.py), [`sequential.py`](sequential.py), [`partitioner.py`](partitioner.py), [`mapper.py`](mapper.py), [`reducer.py`](reducer.py), [`generate_datasets.py`](generate_datasets.py) |
| **2. MPI Architecture, Protocol & Worker Runtime** | *(fill in)* | [`protocol.py`](protocol.py), [`worker.py`](worker.py), [`main.py`](main.py) |
| **3. Coordinator Scheduling, Load Balancing & Fault Tolerance** | *(fill in)* | [`coordinator.py`](coordinator.py) |
| **4. Testing, Benchmarking & Performance Analysis** | *(fill in)* | [`tests/test_word_count.py`](tests/test_word_count.py), [`benchmark.py`](benchmark.py), [`results/`](results/benchmark_results.csv), `graphs/` |

---

## How to Study Your Part (3-Pass Method)

Do not read files passively from top to bottom. For your pillar:

1. **Read in dependency order** (helpers first → core logic → callers), following the numbered sequence below.
2. **Trace one concrete input by hand** (e.g., `"Apple, banana! apple's"` or a 4-process MPI run) through every branch.
3. **Run the hands-on terminal experiments** to verify *why* each defensive check and edge case exists.

### 5-Minute Team Warm-Up (All 4 Members First)

Before splitting up, everyone should skim [`README.md` (lines 1–119)](README.md#L1-L119) for the architecture diagram and project map, then confirm the environment works:

```bash
python main.py --mode sequential --input datasets/small.txt
mpiexec -n 4 python main.py --mode distributed --input datasets/small.txt
```

---

## Member 1 — Problem, Baseline & Data Pipeline

**Goal:** Own everything that happens to text *before* MPI sends it and *after* MPI collects it.

### 1. Exact Reading Order & Subtle Lines to Master

1. **[`utils.py`](utils.py) (179 lines)** — start here because every other module imports it.
   * [`L26–L44`](utils.py#L26-L44) (`tokenize`): Study the regex `r"[^\W_]+(?:'[^\W_]+)*"`. Know *why* it uses `[^\W_]` instead of `\w` (`\w` matches underscores `_`, which should split words, while `[^\W_]` keeps Unicode letters/digits). Notice `(?:'[^\W_]+)*` keeps internal apostrophes (`don't`) while dropping outer quotes (`'hello'`). Curly apostrophes (`’`, `‘`, `ʼ`) are normalized via `_APOSTROPHE_TABLE` first.
   * [`L54–L67`](utils.py#L54-L67) (`read_text_file`): Notice all 3 guards (empty path, missing path, directory check via `os.path.isfile`), `errors="replace"` (prevents stray invalid UTF-8 bytes from crashing a 50 MB run), and `raise DatasetError(...) from error` (preserves exception chaining).
   * [`L73–L90`](utils.py#L73-L90) (`compare_counts`): Notice `set(expected) | set(actual)` — iterating the **union** catches both missing words *and* extra spurious words.
   * [`L112–L114`](utils.py#L112-L114) (`now`): Uses `time.perf_counter()` instead of `time.time()` because it is monotonic and high-resolution (unaffected by OS clock adjustments).
   * [`L139–L179`](utils.py#L139-L179) (`print_table`, `print_top_words`): Notice the deterministic sort key `lambda item: (-item[1], item[0])` — highest count descending, alphabetical tie-breaker.
2. **[`sequential.py`](sequential.py) (28 lines)**
   * [`L17–L28`](sequential.py#L17-L28) (`sequential_word_count`): Notice it takes `text` already in memory (not a filename) so disk I/O is excluded identically in both sequential and distributed timings.
3. **[`partitioner.py`](partitioner.py) (47 lines)**
   * [`L15–L23`](partitioner.py#L15-L23) (`find_split_point`): Scans forward to the first whitespace character (or `len(text)`), guaranteeing no word is ever split across two chunks.
   * [`L26–L47`](partitioner.py#L26-L47) (`split_text`): **Pay special attention to [`L43`](partitioner.py#L43):** `end = find_split_point(text, max(target, start))`. Trace what happens if a single word is longer than `len(text) // num_chunks` — `start` advances past the next `target`, so `max(target, start)` prevents `end` from moving backwards and duplicating text. Also notice it *always* returns exactly `num_chunks` strings (trailing chunks may be `""`).
4. **[`mapper.py`](mapper.py) (29 lines)**
   * [`L21–L29`](mapper.py#L21-L29) (`InvalidTaskError`, `map_chunk`): Notice `text: Optional[str]` and the runtime `isinstance(text, str)` guard — raising `InvalidTaskError` is what triggers permanent task failures when `--invalid-task` sends `text=None`. Understand how `Counter(tokenize(text))` performs **Map + local Combine** in one pass.
5. **[`reducer.py`](reducer.py) (42 lines)**
   * [`L24–L42`](reducer.py#L24-L42) (`shuffle_and_group`, `reduce_word`, `reduce_all`): Trace how `defaultdict(list)` turns partial dicts into `{word: [c1, c2, ...]}` before summing. Know the design trade-off: separating shuffle from reduce is slightly slower than summing directly into one `Counter`, but matches the MapReduce model faithfully and lets the coordinator time `shuffle_time` and `reduce_time` separately.
6. **[`generate_datasets.py`](generate_datasets.py) (124 lines)**
   * [`L62–L100`](generate_datasets.py#L62-L100) (`make_vocabulary`, `generate_text`): Builds a ~20,000-word vocabulary, uses fixed `random.Random(seed)` for deterministic files, applies Zipf-like weights (`1.0 / rank`), and precomputes `cum_weights = list(itertools.accumulate(weights))` so `rng.choices` runs fast across 50 MB of generated prose.

### 2. Hands-On Experiments to Run

```bash
# 1. Test tokenizer normalization and edge cases directly
python -c "from utils import tokenize; print(tokenize(\"Don’t split_words! 'quoted' 2024\"))"

# 2. Watch max(target, start) handle a giant word across 4 chunks
python -c "from partitioner import split_text; print(split_text('supercalifragilistic a b', 4))"

# 3. Trace full Partition -> Map -> Shuffle -> Reduce manually without MPI
python -c "from partitioner import split_text; from mapper import map_chunk; from reducer import shuffle_and_group, reduce_all; cs = split_text('apple banana apple cherry banana', 2); ps = [map_chunk(c) for c in cs]; g = shuffle_and_group(ps); print('chunks:', cs, '\npartials:', ps, '\ngrouped:', dict(g), '\nreduced:', reduce_all(g))"

# 4. Run the sequential baseline
python main.py --mode sequential --input datasets/medium.txt
```

### 3. Self-Check ("You Know Every Line" Test)

- [ ] Why would `split_text` corrupt output if line 43 used `target` instead of `max(target, start)`?
- [ ] Why must `sequential.py` and `mapper.py` share the exact same `tokenize()` function?
- [ ] On `large.txt`, roughly how many entries does a worker return with local combining (~22k unique keys) vs. without it (~8.9M `(word, 1)` pairs)?

---

## Member 2 — MPI Architecture, Protocol & Worker Runtime

**Goal:** Own how `mpiexec` spawns independent processes, how Rank 0 and Workers talk without deadlocking, and how CLI modes and clean shutdown work.

### 1. Exact Reading Order & Subtle Lines to Master

1. **[`protocol.py`](protocol.py) (126 lines)**
   * [`L26–L126`](protocol.py#L26-L126): Memorize the `MessageTag(IntEnum)` constants (`TAG_TASK=1`, `TAG_RESULT=2`, `TAG_ERROR=3`, `TAG_TERMINATE=4`) and the `TypedDict` contracts (`TaskMessage`, `ResultMessage`, `ErrorMessage`, `JobStats`, `AveragedJobStats`, `RunSummary`). Understand that lowercase `comm.send` / `comm.recv` in `mpi4py` uses Python **pickle** (works with plain dicts matching those `TypedDict` schemas, adds serialization overhead), whereas uppercase `Send` / `Recv` requires contiguous memory buffers (e.g., NumPy arrays).
2. **[`worker.py`](worker.py) (94 lines)**
   * [`L37–L55`](worker.py#L37-L55) (`process_task`): Trace the execution order — validates task dict structure, checks `simulate_failure` *before* mapping (raises `SimulatedWorkerError`), times *only* `map_chunk()` (excluding MPI messaging), and converts `Counter` to `dict(local_counts)` before returning a `ResultMessage`.
   * [`L58–L94`](worker.py#L58-L94) (`worker_loop`): Trace every branch of the `while True:` loop:
     * [`L61`](worker.py#L61) & [`L65–L66`](worker.py#L65-L66): Passes `status = MPI.Status()` with `tag=MPI.ANY_TAG` so the worker can receive either `TAG_TASK` or `TAG_TERMINATE` and inspect `status.Get_tag()`.
     * [`L71–L79`](worker.py#L71-L79): Even an unexpected tag gets a `TAG_ERROR` reply (`ErrorMessage` with `"task_id": None`) instead of being silently ignored (prevents coordinator deadlock).
     * [`L81–L91`](worker.py#L81-L91): `except Exception` catches any task-level failure (`InvalidTaskError`, `SimulatedWorkerError`, etc.), sends `TAG_ERROR`, and `continue`s — keeping the worker alive for retries and eventual `TAG_TERMINATE`.
3. **[`main.py`](main.py) (340 lines)**
   * [`L45–L110`](main.py#L45-L110): Custom argparse validators (`parse_id_list`, `positive_int`) and all CLI flags across the 4 modes (`sequential`, `distributed`, `benchmark`, `plot`).
   * [`L116–L133`](main.py#L116-L133) & [`L164–L177`](main.py#L164-L177): Notice **lazy imports** (`from mpi4py import MPI` only inside `run_distributed_mode`, `from benchmark import ...` only in benchmark/plot). Sequential mode works without `mpi4py`, and MPI workers never import `matplotlib`.
   * [`L170–L177`](main.py#L170-L177): **SPMD fork** — every MPI rank runs `main.py`; ranks `!= 0` enter `worker_loop(comm)` and return `0` when terminated; only Rank 0 continues past line 177.
   * [`L180–L185`](main.py#L180-L185): **Critical anti-deadlock path** — if `read_text_file` raises `DatasetError`, Rank 0 calls `terminate_workers(comm)` *before* returning `1`, so workers do not block forever in `comm.recv`.
   * [`L195–L216`](main.py#L195-L216): `terminate_workers(comm)` sits *outside* the `for repeat in range(args.repeats):` loop so workers remain alive across repetitions. On an unexpected coordinator exception (`L210–L216`), `comm.Abort(1)` terminates the entire MPI job cleanly instead of hanging.
   * [`L139–L161`](main.py#L139-L161) (`average_stats`): Averages the 8 numeric timing keys over all repeats into an `AveragedJobStats` dict. *(Sharp detail to notice: it copies `compute_per_worker` from `all_stats[0]`, while [`L290`](main.py#L290) prints `(last run)`.)*
   * [`L221–L265`](main.py#L221-L265): Post-job sequential validation (`--baseline-repeats`), `--json-out` `RunSummary` handoff for `benchmark.py` / `pytest`, and exit codes (`0` success, `1` input/runtime error, `2` validation mismatch).

### 2. Hands-On Experiments to Run

```bash
# 1. Watch SPMD execution (every rank runs the same command independently)
mpiexec -n 4 python -c "from mpi4py import MPI; c=MPI.COMM_WORLD; print(f'rank {c.Get_rank()} of {c.Get_size()}')"

# 2. Run standard distributed mode and inspect the timing breakdown & per-worker table
mpiexec -n 4 python main.py --mode distributed --input datasets/medium.txt

# 3. Verify missing-file clean shutdown (exits fast with code 1 instead of hanging)
mpiexec -n 4 python main.py --mode distributed --input datasets/does_not_exist.txt

# 4. Inspect the JSON output contract produced by --json-out
mpiexec -n 4 python main.py --mode distributed --input datasets/small.txt --json-out tmp_out.json
python -c "import os, json; print(json.dumps(json.load(open('tmp_out.json')), indent=2)); os.remove('tmp_out.json')"
```

### 3. Self-Check ("You Know Every Line" Test)

- [ ] Trace what happens on Ranks `0, 1, 2, 3` if line 184 (`terminate_workers(comm)`) were removed and a missing input file were passed.
- [ ] Why does this project use separate MPI processes instead of Python `threading` for CPU-bound word counting? (Python's GIL + distributed-memory message-passing model.)
- [ ] Explain why blocking `comm.send` / `comm.recv` cannot deadlock in this protocol.

---

## Member 3 — Coordinator Scheduling, Load Balancing & Fault Tolerance

**Goal:** Own every single line of [`coordinator.py`](coordinator.py) (349 lines) — the orchestration brain of Rank 0. Study it in 5 blocks with pen and paper.

### 1. Exact Reading Order & Subtle Lines to Master

1. **`JobState` ([`L51–L112`](coordinator.py#L51-L112))** — bookkeeping & retry state machine.
   * [`L73–L79`](coordinator.py#L73-L79) (`record_result`): Accumulates compute time per worker with `get(worker, 0.0) + message["compute_time"]` because in dynamic mode each worker completes multiple chunks.
   * [`L81–L112`](coordinator.py#L81-L112) (`record_error`): Always prints errors with `flush=True` ([`L89`](coordinator.py#L89)) even when `verbose=False`. Read [`L96–L112`](coordinator.py#L96-L112) carefully:
     * When `task["attempt"] < self.max_retries`, it builds a new `TaskMessage` with `attempt + 1` and `simulate_failure=False`.
     * **Why this matters:** Transient faults (`--simulate-failure`) flip `simulate_failure` to `False` and succeed on retry, whereas permanent faults (`--invalid-task`) keep `text=None` and fail every attempt until recorded in `self.failed_tasks`.
2. **`make_tasks` & `_receive` ([`L115–L145`](coordinator.py#L115-L145))**
   * [`L115–L138`](coordinator.py#L115-L138): Wraps each chunk in a `TaskMessage`; `invalid_tasks` replaces `"text"` with `None`; `fail_tasks` sets `"simulate_failure": True`.
   * [`L141–L145`](coordinator.py#L141-L145): `_receive(comm, source)` returns `(tag, source_rank, message)` using `MPI.ANY_TAG` and a parameterized `source` (specific rank for static, `MPI.ANY_SOURCE` for dynamic).
3. **`run_static` ([`L148–L199`](coordinator.py#L148-L199))** — round-based static scheduling + worker reassignment.
   * [`L168–L178`](coordinator.py#L168-L178): **Two separate loops** — sends all tasks in the round *first*, then receives all replies. Merging them into one send-then-recv loop would serialize execution across workers!
   * [`L182–L198`](coordinator.py#L182-L198): **Trace the reassignment loop by hand** with `workers = [1, 2, 3]` and tasks `0, 1` failing:
     * `offset` starts at `1` in `(start + offset) % len(workers)` so retries go to a *different* worker first.
     * `busy = set()` enforces "at most 1 task per worker per round" (keeping deadlock freedom intact).
     * Python's `for ... else:` ([`L195–L197`](coordinator.py#L195-L197)) handles the case where there are more retries than available workers by deferring leftovers into `still_waiting` for the next round.
4. **`run_dynamic` ([`L202–L235`](coordinator.py#L202-L235))** — work-stealing / master-worker task queue.
   * [`L212–L220`](coordinator.py#L212-L220): Loads `len(workers) * chunks_per_worker` chunks into a `deque` and deals 1 initial task to each worker (`outstanding` counts in-flight tasks).
   * [`L222–L235`](coordinator.py#L222-L235): `MPI.ANY_SOURCE` services whichever worker finishes first → decrements `outstanding` → on `TAG_ERROR`, pushes `retry` to the **back** of the queue (`queue.append(retry)`) → immediately gives that idle worker `queue.popleft()` and increments `outstanding`.
5. **`run_coordinator_only`, `run_mapreduce_job`, `terminate_workers` ([`L238–L349`](coordinator.py#L238-L349))**
   * [`L238–L257`](coordinator.py#L238-L257): Fallback for `mpiexec -n 1` (`workers == []`) — runs `map_chunk` locally on Rank 0. *(Note: `--simulate-failure` is not checked here because there are no workers; `--invalid-task` still fails via `map_chunk(None)`.)*
   * [`L281–L318`](coordinator.py#L281-L318): Runs and times all 4 phases: Partition → Map → Shuffle/Group (note `sorted(state.results)` on [`L310`](coordinator.py#L310) for deterministic grouping) → Reduce.
   * [`L323–L334`](coordinator.py#L323-L334): **Memorize the overhead breakdown**:
     * `compute_time = max(compute_per_worker.values())` (busiest worker = parallel critical path).
     * `communication_time = max(map_phase_time - max_compute, 0.0)` (pickling + transfer + load-imbalance waiting, clamped at `0.0`).
   * [`L346–L349`](coordinator.py#L346-L349): `terminate_workers` sends `None` with `TAG_TERMINATE` to ranks `1..size-1`.

### 2. Hands-On Experiments to Run

```bash
# 1. Watch static reassignment logs (notice task 0 and 2 move to different workers!)
mpiexec -n 4 python main.py --mode distributed --input datasets/medium.txt --simulate-failure 0,2

# 2. Watch dynamic queue handle a permanent fault (validation catches exact missing words)
mpiexec -n 4 python main.py --mode distributed --input datasets/medium.txt --strategy dynamic --invalid-task 5 --max-retries 2

# 3. Watch p=1 coordinator-only fallback
mpiexec -n 1 python main.py --mode distributed --input datasets/small.txt
```

### 3. Self-Check ("You Know Every Line" Test)

- [ ] In `run_static`, why does [`L187`](coordinator.py#L187) iterate `range(1, len(workers) + 1)` instead of `range(0, len(workers))`, and what happens when there is only 1 worker (`p = 2`)?
- [ ] In `run_dynamic`, why is `outstanding` guaranteed to reach `0` even when tasks fail repeatedly?
- [ ] Why did `dynamic` have higher `shuffle_time` than `static` at `p = 8` on `large.txt` (`0.1305 s` vs `0.0265 s`)? *(Hint: 7 workers × 4 chunks = 28 intermediate dicts to shuffle on Rank 0 instead of 7!)*
- [ ] What kinds of failures are *not* handled by standard MPI here? *(OS process crashes like `kill -9` abort the communicator unless ULFM is used.)*

---

## Member 4 — Testing, Benchmarking & Performance Analysis

**Goal:** Own correctness verification, benchmark methodology, CSV/plot generation, and the mathematical interpretation of every performance graph.

### 1. Exact Reading Order & Subtle Lines to Master

1. **[`tests/test_word_count.py`](tests/test_word_count.py) (216 lines)**
   * [`L37–L46`](tests/test_word_count.py#L37-L46): Hand-verified `SMALL_EXPECTED` ground truth for `datasets/small.txt`.
   * [`L52–L92`](tests/test_word_count.py#L52-L92): Unit tests for `tokenize`, `map_chunk` (including `InvalidTaskError`), `shuffle_and_group`, `reduce_all`, and chunk reassembly `"".join(chunks) == text`.
   * [`L95–L106`](tests/test_word_count.py#L95-L106): **Randomized property test** (`@pytest.mark.parametrize("seed", range(20))`) — checks 20 random texts × 6 chunk counts (`1, 2, 3, 4, 7, 16`) with pathological inputs (`"LONGWORD"*20`, `"ünïcode"`, tabs/newlines) to prove partitioning never splits a token. (Accounts for 20 of the 41 tests.)
   * [`L137–L163`](tests/test_word_count.py#L137-L163): MPI test harness — `needs_mpi = pytest.mark.skipif(...)` cleanly skips MPI tests if `mpiexec` is unavailable; `run_mpi()` runs a real `mpiexec` subprocess writing `--json-out` into pytest's `tmp_path` with a 120s timeout.
   * [`L166–L216`](tests/test_word_count.py#L166-L216): 10 real end-to-end MPI tests: `3 proc counts × 2 strategies` on `small.txt`, `empty.txt`, missing file (`returncode == 1`), transient retry (`retries == 2`, `correct is True`), and permanent failure (`returncode == 2`, `"0"` string key in JSON `failed_tasks`).
2. **[`benchmark.py`](benchmark.py) (393 lines)**
   * [`L39–L76`](benchmark.py#L39-L76): The 18 `CSV_COLUMNS` and the `BenchmarkRow` `TypedDict` schema shared by the runner and plotter.
   * [`L79–L90`](benchmark.py#L79-L90) (`find_mpiexec`): Prefers `mpiexec` inside the active virtualenv (`os.path.dirname(sys.executable)`) before falling back to system `PATH` (`mpiexec` or `mpirun`).
   * [`L93–L120`](benchmark.py#L93-L120) (`run_distributed_once`): Allocates a temp JSON file via `tempfile.mkstemp`, runs `mpiexec` **once** with `--repeats N` (so MPI startup overhead is *not* counted in `Tp`) and `--baseline-repeats 1` (validates once without wasting repeated sequential time), and deletes the temp file in `finally:`.
   * [`L123–L189`](benchmark.py#L123-L189) (`run_benchmark`): Skips `processes > os.cpu_count()` ([`L151–L153`](benchmark.py#L151-L153)) to prevent oversubscription distortion, computes `speedup = seq_time / tp` and `efficiency = speedup / processes` (using total MPI processes `p`, *including* Rank 0), writes CSV, draws graphs, and returns exit code `2` if any run failed validation.
   * [`L192–L229`](benchmark.py#L192-L229) (`save_csv`, `load_csv`): Saves floats to 6 decimal places and parses CSV strings back into typed `BenchmarkRow` dicts (`int`, `float`, `bool`) so `--mode plot` can redraw graphs standalone.
   * [`L290–L393`](benchmark.py#L290-L393) (`plot_results`):
     * [`L292`](benchmark.py#L292): `matplotlib.use("Agg")` enables headless PNG rendering without a GUI display.
     * [`L299–L300`](benchmark.py#L299-L300): Sorts datasets by `size_bytes` so colors and `largest = datasets[-1]` are ordered `small → medium → large`.
     * Trace all 5 plots: multi-panel `execution_time.png` ([`L310–L328`](benchmark.py#L310-L328), separate y-axes because `small.txt` is ~0.1 ms while `large.txt` is ~2 s), `speedup.png` & `efficiency.png` ([`L330–L349`](benchmark.py#L330-L349)), log–log `scalability.png` ([`L351–L366`](benchmark.py#L351-L366)), and stacked-bar `time_breakdown.png` ([`L368–L393`](benchmark.py#L368-L393), accumulating `bottoms` per phase against `Tseq`).
3. **[`results/benchmark_results.csv`](results/benchmark_results.csv) & [`results/benchmark_results_dynamic.csv`](results/benchmark_results_dynamic.csv)**
   * Compare rows 10–13 (`large.txt`) across both CSVs and match them visually to the PNGs in `graphs/` and `graphs/dynamic/`.

### 2. Hands-On Experiments to Run

```bash
# 1. Run all 41 automated unit + MPI integration tests
python -m pytest -v tests/

# 2. Re-draw all 5 graphs directly from the existing CSV (no MPI needed)
python main.py --mode plot

# 3. Run a quick custom benchmark on medium.txt only
python main.py --mode benchmark --datasets datasets/medium.txt --procs 1 2 4 --repeats 2 --results results/test_run.csv --graphs graphs/test_run
```

### 3. Self-Check ("You Know Every Line" Test)

- [ ] Why does `run_distributed_once` pass `--repeats` *into* `main.py` instead of calling `subprocess.run(mpiexec ...)` in a loop?
- [ ] Why is `execution_time.png` split into 3 panels while `scalability.png` uses log–log axes?
- [ ] What is the theoretical upper bound on efficiency `E(p)` for `p = 2`, `p = 4`, and `p = 8` in a dedicated-coordinator design? *(Answers: `1/2 = 0.50`, `3/4 = 0.75`, `7/8 = 0.875` — because Rank 0 never maps when `p > 1`.)*
- [ ] Why does `small.txt` get slower as `p` increases, and what limits speedup at `p = 8` on `large.txt` (`2.14×`)? *(IPC latency vs. work size; Amdahl's Law on serial Rank 0 phases + hybrid P-core/E-core hardware limits.)*

---

## Final Step: The 15-Minute Team Integration Drill

After everyone completes their individual study (~45–60 min), meet for 15 minutes and trace **one single command** around the table, passing the baton across all 4 owners:

```bash
mpiexec -n 4 python main.py --mode distributed --input datasets/medium.txt --simulate-failure 0
```

1. **Member 2** starts at [`main.py:319`](main.py#L319) → forks Rank 0 vs. Ranks `1, 2, 3` → reads `medium.txt` → calls `run_mapreduce_job`.
2. **Member 3** enters [`coordinator.py:260`](coordinator.py#L260) → hands off to **Member 1** to explain `split_text` → sends `TAG_TASK` to Ranks `1, 2, 3`.
3. **Member 2** traces Ranks `1, 2, 3` waking up in [`worker.py:65`](worker.py#L65) → Rank 1 raises `SimulatedWorkerError` (`TAG_ERROR`), Ranks 2 & 3 call **Member 1's** `map_chunk` (`TAG_RESULT`).
4. **Member 3** traces `JobState.record_error` → round-2 reassignment of task 0 to Rank 2 → calls **Member 1's** `shuffle_and_group` and `reduce_all`.
5. **Member 2** calls `terminate_workers` and validates against sequential → **Member 4** explains how `benchmark.py` aggregates those exact stats into `speedup.png` and `time_breakdown.png`.
