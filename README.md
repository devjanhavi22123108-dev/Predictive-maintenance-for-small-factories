# Machine-Adaptive AI-Based Tool-Wear Estimation for CNC Milling

Estimate the flank wear **VB** (mm) of a CNC milling cutting tool from sensor
measurements, using the NASA Milling Wear dataset, with a longer-term goal of
machine-specific calibration.

**Scope:** CNC milling only. All data so far comes from a single machine
(a Matsuura MC-510V), so this project makes **no claim of cross-machine
generalisation**. Any adaptation experiment using only this dataset will be
labelled as simulated.

**Status:** Phase 0 (repository and environment setup) only. No data analysis
or modelling has been done yet.

## Repository layout

```
CNC-Tool-Wear-Estimation/
├── data/
│   ├── raw/            READ-ONLY original and provided files (see data/raw/README.md)
│   └── processed/      generated datasets and features (not tracked by Git)
├── notebooks/          Jupyter notebooks
├── src/                project code (paths.py, check_environment.py, ...)
├── models/             saved models (not tracked by Git)
├── reports/            figures and written reports
├── dashboard/          Streamlit app (later phase)
├── tests/              unit tests
├── requirements.txt    Python dependencies
├── pytest.ini          test configuration
└── .gitignore
```

## Setup

Requires **Python 3.12** (the version this was tested on) and Git.

### 1. Get the code

```bash
git clone <your-repository-url> CNC-Tool-Wear-Estimation
cd CNC-Tool-Wear-Estimation
```

### 2. Create and activate a virtual environment

macOS / Linux:
```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows (PowerShell):
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
(If PowerShell blocks the script, run
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, then retry.)

You should see `(.venv)` at the start of your prompt.

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Place the raw data

The data files are too large for Git. Put them exactly here:

```
data/raw/nasa_original/mill.mat
data/raw/nasa_original/Readme.pdf
data/raw/provided_cleaned/clean_milling_data.csv
```

Then make them read-only (macOS / Linux / Git Bash):
```bash
chmod 444 data/raw/nasa_original/* data/raw/provided_cleaned/*
```
On Windows, right-click each file, choose Properties, and tick "Read-only".
(Details and checksum verification: `data/raw/README.md`.)

### 5. Verify everything

```bash
python -m src.check_environment
python -m unittest discover -s tests -t . -v
```

Expected: `RESULT: PASS` from the first command and `OK` from the second.
Once pytest is installed you can also run `pytest`.

### 6. Lock the exact versions (first time only)

`streamlit`, `pytest` and `notebook` are listed in `requirements.txt` without
version numbers. After step 3, run `pip freeze`, copy the exact versions of
those three packages into `requirements.txt`, and commit.

## Rules this project follows

- Raw data is never modified, overwritten or deleted by project code.
  Every output path goes through `src.paths.safe_output_path()`, which refuses
  to write inside `data/raw/`.
- Processed data and features live in `data/processed/`, separate from raw data.
- Nothing is silently dropped from the data. Any exclusion is logged and justified.
- Unknown metadata (units, sampling rates, provenance) is marked unknown, not guessed.

## What has and has not been verified (Phase 0)

Verified by actually running it where this repository was built:
- Folder structure created and Git repository initialised.
- The raw-data copies are byte-identical to the supplied files, with SHA-256
  checksums recorded and re-checked.
- `python -m src.check_environment` passes, and 15 unit tests pass
  (run with `unittest`).

**Not verified there, so please check on your machine:**
- `pip install -r requirements.txt` was **not run**: the build environment had
  no internet access. The seven pinned packages were already installed
  at the pinned versions; `streamlit`, `pytest` and `notebook` were not
  installed there at all.
- The virtual environment used there was created with `--system-site-packages`
  to work offline. It is **not** the isolated environment that the
  instructions above create.
- The build environment ran as an administrator (root), which ignores file
  permissions, so the "read-only" protection was checked by reading the
  permission bits, not by attempting a write.
- The test files are written to also work with pytest, but pytest itself has
  not been run.
- Windows instructions are written but untested.
- The Git author identity in the history is a placeholder
  (`CNC Project Student <student@example.com>`).
