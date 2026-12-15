# Running Distributed MapReduce + Presentation UI on Any System

This guide explains how to run the **Distributed MapReduce (Python + MPI)** application and its **Presentation Dashboard** on another machine — either via **Docker** (recommended, zero local MPI setup) or natively on **Windows / Linux / macOS**.

---

## Option 1: Run with Docker (Recommended)

Works identically on Windows, macOS, and Linux without installing Python or MPI locally.

### Using Docker Compose
```bash
docker compose up --build
```
Then open **http://127.0.0.1:8765** in your browser.

### Using plain Docker CLI
```bash
docker build -t distributed-mapreduce .
docker run --rm -p 8765:8765 distributed-mapreduce
```

### Run CLI commands or tests inside the container
```bash
# Run the test suite
docker run --rm distributed-mapreduce pytest -v tests/

# Run distributed MPI word count directly
docker run --rm distributed-mapreduce mpiexec -n 4 python main.py --mode distributed --input datasets/medium.txt
```

---

## Option 2: Run Natively on Linux (Ubuntu / Debian)

```bash
# 1. Install MPI and Python
sudo apt update
sudo apt install -y mpich libmpich-dev python3 python3-venv python3-dev

# 2. Create a virtual environment and install dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Start the Presentation UI
python ui_server.py
```
Open **http://127.0.0.1:8765** in your browser.

---

## Option 3: Run Natively on macOS

```bash
# 1. Install MPICH and Python via Homebrew
brew install mpich python@3.12

# 2. Create a virtual environment and install dependencies
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 3. Start the Presentation UI
python ui_server.py
```
Open **http://127.0.0.1:8765** in your browser.

---

## Option 4: Run Natively on Windows (PowerShell)

```powershell
# 1. Install Python 3.12 and Microsoft MPI
winget install --id Python.Python.3.12 -s winget --accept-package-agreements --accept-source-agreements
winget install --id Microsoft.msmpi -s winget --accept-package-agreements --accept-source-agreements

# 2. Create a virtual environment and install dependencies
py -3.12 -m venv .venv-win
.\.venv-win\Scripts\pip.exe install -r requirements.txt

# 3. Start the Presentation UI
$env:PATH = "C:\Program Files\Microsoft MPI\Bin;$env:PATH"
.\.venv-win\Scripts\python.exe ui_server.py
```
Open **http://127.0.0.1:8765** in your browser.

---

## Quick Verification Commands

```bash
# Run all 41 automated unit + MPI integration tests
python -m pytest -v tests/

# Run distributed mode with fault-tolerance demo (transient failure on tasks 0 and 2)
mpiexec -n 4 python main.py --mode distributed --input datasets/medium.txt --simulate-failure 0,2
```
