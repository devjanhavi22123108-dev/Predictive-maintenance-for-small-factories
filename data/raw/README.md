# Raw data

**Rule: nothing in this folder is ever modified, overwritten or deleted by project code.**
Processed data and generated features go in `data/processed/`, never here.

The data files are too large for Git (about 220 MB), so Git tracks only
`CHECKSUMS.sha256` (their SHA-256 fingerprints), this README and `.gitkeep`
placeholders. You must place the files yourself (see below).

## Expected layout

```
data/raw/
├── CHECKSUMS.sha256                      (tracked in Git)
├── nasa_original/
│   ├── mill.mat                          original NASA struct array (1x167)
│   └── Readme.pdf                        original NASA documentation
└── provided_cleaned/
    └── clean_milling_data.csv            cleaned CSV supplied with the project
```

## What each file is

| File | Status |
|---|---|
| `nasa_original/mill.mat` | Original NASA Milling Wear data (MATLAB v5 file dated 2007 in its header). Contains the machining parameters `DOC`, `feed`, `material` and `time` that the CSV lacks. |
| `nasa_original/Readme.pdf` | Original documentation by K. Goebel (NASA Ames) and A. Agogino (UC Berkeley). Source of the experimental conditions, sensor descriptions and the 250 Hz sampling rate for the RMS-processed AE and vibration signals. |
| `provided_cleaned/clean_milling_data.csv` | A **derived** file, not an original NASA file. Made by a teammate of the project owner from the original data, using `scripts/teammate_clean_milling_data.py`. That script reshapes each run into one row per sample and drops the columns `DOC`, `feed`, `material` and `time`. It removes no runs, and it would have skipped rows with missing or infinite readings, but the original has none, so no rows were skipped. Running the script on this `mill.mat` reproduces the CSV value for value (checked; the two differ only in line-ending style, Windows versus Linux). |

## Where the files came from

- `mill.mat` and `Readme.pdf`: supplied by the project owner. The website or link
  they were originally downloaded from, and the date, are **not yet known**.
  `TODO: ask the teammate who downloaded the data.`
- `clean_milling_data.csv`: emailed to the project owner by a teammate, who made it
  with `scripts/teammate_clean_milling_data.py`.
- Not yet confirmed with the teammate: whether `mill.mat` is the exact file she
  started from. Running her script on this `mill.mat` gives her CSV exactly,
  which strongly suggests it is.

## Verifying your copy

From the repository root:

```bash
cd data/raw
sha256sum -c CHECKSUMS.sha256        # Linux / Git Bash
# macOS:  shasum -a 256 -c CHECKSUMS.sha256
# Windows PowerShell: Get-FileHash <file> -Algorithm SHA256   (compare by eye)
```

Or run `python -m src.check_environment`, which does the same check.

## Making the files read-only (recommended)

```bash
chmod 444 nasa_original/* provided_cleaned/*
```

This protects against accidental overwrites by a normal (non-admin) user.
It is a safety guard, not security: the file owner can undo it.