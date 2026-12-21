"""
ui_server.py - Local presentation web server for Distributed MapReduce.

Serves a clean presentation dashboard at http://127.0.0.1:8765 that runs the
real MPI MapReduce project locally and visualizes benchmarks and live runs.
Uses only the Python standard library.
"""

from __future__ import annotations

import csv
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT_DIR = Path(__file__).resolve().parent
UI_DIR = ROOT_DIR / "ui"
DATASETS_DIR = ROOT_DIR / "datasets"
RESULTS_DIR = ROOT_DIR / "results"
GRAPHS_DIR = ROOT_DIR / "graphs"

DEFAULT_PORT = 8765


def find_mpiexec() -> str:
    """Locate mpiexec on PATH or in the standard MS-MPI install directory."""
    for candidate in ("mpiexec", "mpirun"):
        found = shutil.which(candidate)
        if found:
            return found
    msmpi = Path(r"C:\Program Files\Microsoft MPI\Bin\mpiexec.exe")
    if msmpi.is_file():
        return str(msmpi)
    raise FileNotFoundError("mpiexec not found on PATH or in C:\\Program Files\\Microsoft MPI\\Bin")


def parse_time_to_ms(value_str: str) -> float:
    """Convert formatted time strings like '132.942 ms' or '1.230 s' to ms."""
    parts = value_str.strip().split()
    if len(parts) != 2:
        return 0.0
    num = float(parts[0])
    unit = parts[1].lower()
    if unit == "s":
        return num * 1000.0
    if unit == "ms":
        return num
    if unit == "us":
        return num / 1000.0
    return num


def parse_stdout_details(stdout: str) -> dict[str, Any]:
    """Extract coordinator logs, per-worker compute times, and top words from stdout."""
    coordinator_logs: list[str] = []
    worker_times: list[dict[str, Any]] = []
    top_words: list[dict[str, Any]] = []

    in_worker_table = False
    in_top_words = False

    worker_re = re.compile(r"^\|\s*rank\s+(\d+)\s*\|\s*([^|]+?)\s*\|$")
    word_re = re.compile(r"^\|\s*(\d+)\s*\|\s*([^|]+?)\s*\|\s*([\d,]+)\s*\|$")

    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if line.startswith("[coordinator]"):
            coordinator_logs.append(line)

        if "Computation time per worker" in line:
            in_worker_table = True
            in_top_words = False
            continue
        if "Top " in line and "Word Frequencies" in line:
            in_top_words = True
            in_worker_table = False
            continue
        if line.startswith("===="):
            if worker_times:
                in_worker_table = False
            if top_words:
                in_top_words = False
            continue

        if in_worker_table:
            m = worker_re.match(line)
            if m:
                worker_times.append({
                    "rank": int(m.group(1)),
                    "time_str": m.group(2).strip(),
                    "time_ms": parse_time_to_ms(m.group(2)),
                })

        if in_top_words:
            m = word_re.match(line)
            if m:
                top_words.append({
                    "rank": int(m.group(1)),
                    "word": m.group(2).strip(),
                    "count": int(m.group(3).replace(",", "")),
                })

    return {
        "coordinator_logs": coordinator_logs,
        "worker_times": worker_times,
        "top_words": top_words,
    }


def load_benchmark_csv(path: Path) -> list[dict[str, Any]]:
    """Read a benchmark CSV into typed dicts."""
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    int_cols = {"size_bytes", "num_words", "unique_words", "processes", "workers", "repeats"}
    float_cols = {
        "sequential_time", "distributed_time", "partition_time", "compute_time",
        "communication_time", "shuffle_time", "reduce_time", "speedup", "efficiency",
    }
    with path.open("r", encoding="utf-8", newline="") as handle:
        for raw in csv.DictReader(handle):
            row: dict[str, Any] = {}
            for k, v in raw.items():
                if k in int_cols:
                    row[k] = int(v)
                elif k in float_cols:
                    row[k] = float(v)
                elif k == "correct":
                    row[k] = v.strip().lower() == "true"
                else:
                    row[k] = v
            rows.append(row)
    return rows


class DashboardHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the Distributed MapReduce presentation UI."""

    def log_message(self, format: str, *args: Any) -> None:
        # Keep console output clean during presentations.
        pass

    def _send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, file_path: Path, content_type: str) -> None:
        if not file_path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        data = file_path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/" or path == "/index.html":
            self._send_file(UI_DIR / "index.html", "text/html; charset=utf-8")
            return

        if path.startswith("/graphs/") and path.endswith(".png"):
            rel = path.lstrip("/")
            target = (ROOT_DIR / rel).resolve()
            if GRAPHS_DIR.resolve() in target.parents:
                self._send_file(target, "image/png")
                return
            self.send_error(HTTPStatus.FORBIDDEN)
            return

        if path == "/api/info":
            datasets = []
            if DATASETS_DIR.is_dir():
                for p in sorted(DATASETS_DIR.glob("*.txt"), key=lambda x: x.stat().st_size):
                    datasets.append({
                        "name": p.name,
                        "path": f"datasets/{p.name}",
                        "size_bytes": p.stat().st_size,
                    })
            try:
                mpi_path = find_mpiexec()
            except FileNotFoundError:
                mpi_path = None
            self._send_json({
                "datasets": datasets,
                "cpu_count": os.cpu_count() or 4,
                "mpiexec": mpi_path,
                "python": sys.executable,
            })
            return

        if path == "/api/benchmarks":
            static_rows = load_benchmark_csv(RESULTS_DIR / "benchmark_results.csv")
            dynamic_rows = load_benchmark_csv(RESULTS_DIR / "benchmark_results_dynamic.csv")
            static_graphs = sorted(
                f"/graphs/{p.name}" for p in GRAPHS_DIR.glob("*.png")
            ) if GRAPHS_DIR.is_dir() else []
            dyn_dir = GRAPHS_DIR / "dynamic"
            dynamic_graphs = sorted(
                f"/graphs/dynamic/{p.name}" for p in dyn_dir.glob("*.png")
            ) if dyn_dir.is_dir() else []
            self._send_json({
                "static": static_rows,
                "dynamic": dynamic_rows,
                "static_graphs": static_graphs,
                "dynamic_graphs": dynamic_graphs,
            })
            return

        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/run":
            self.send_error(HTTPStatus.NOT_FOUND)
            return

        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON body: {exc}"}, status=400)
            return

        processes = max(1, min(16, int(body.get("processes", 4))))
        strategy = "dynamic" if body.get("strategy") == "dynamic" else "static"
        chunks_per_worker = max(1, min(32, int(body.get("chunks_per_worker", 4))))
        max_retries = max(0, min(10, int(body.get("max_retries", 2))))
        simulate_failure = str(body.get("simulate_failure", "")).strip()
        invalid_task = str(body.get("invalid_task", "")).strip()
        custom_text = body.get("custom_text")
        dataset = str(body.get("dataset", "datasets/medium.txt")).strip()

        temp_input_path: str | None = None
        if custom_text is not None and str(custom_text).strip() != "":
            fd, temp_input_path = tempfile.mkstemp(prefix="mr_custom_", suffix=".txt")
            os.close(fd)
            Path(temp_input_path).write_text(str(custom_text), encoding="utf-8")
            input_arg = temp_input_path
        else:
            candidate = (ROOT_DIR / dataset).resolve()
            if not candidate.is_file() or DATASETS_DIR.resolve() not in candidate.parents:
                self._send_json({"error": f"Invalid dataset: {dataset}"}, status=400)
                return
            input_arg = str(candidate)

        fd_json, json_path = tempfile.mkstemp(prefix="mr_ui_", suffix=".json")
        os.close(fd_json)

        try:
            mpiexec = find_mpiexec()
            cmd = [
                mpiexec,
                "-n", str(processes),
                sys.executable,
                str(ROOT_DIR / "main.py"),
                "--mode", "distributed",
                "--input", input_arg,
                "--strategy", strategy,
                "--chunks-per-worker", str(chunks_per_worker),
                "--max-retries", str(max_retries),
                "--baseline-repeats", "1",
                "--json-out", json_path,
            ]
            if simulate_failure:
                cmd.extend(["--simulate-failure", simulate_failure])
            if invalid_task:
                cmd.extend(["--invalid-task", invalid_task])

            proc = subprocess.run(
                cmd,
                cwd=str(ROOT_DIR),
                capture_output=True,
                text=True,
                timeout=120,
            )

            summary: dict[str, Any] | None = None
            json_file = Path(json_path)
            if json_file.is_file() and json_file.stat().st_size > 0:
                summary = json.loads(json_file.read_text(encoding="utf-8"))

            details = parse_stdout_details(proc.stdout)
            self._send_json({
                "exit_code": proc.returncode,
                "command": " ".join(cmd),
                "summary": summary,
                "worker_times": details["worker_times"],
                "top_words": details["top_words"],
                "coordinator_logs": details["coordinator_logs"],
                "raw_output": proc.stdout + ("\n" + proc.stderr if proc.stderr else ""),
            })
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=500)
        finally:
            Path(json_path).unlink(missing_ok=True)
            if temp_input_path:
                Path(temp_input_path).unlink(missing_ok=True)


def main() -> None:
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", DEFAULT_PORT))
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    print(f"Distributed MapReduce Presentation UI running at http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down UI server.")
        server.server_close()


if __name__ == "__main__":
    main()
