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
| `provided_cleaned/clean_milling_data.csv` | A **derived** file, not an original NASA file. **Who produced it and which cleaning steps were applied is unknown.** It must always be checked against `mill.mat`, never trusted by default. |

## Where the files came from

The three files were supplied by the project owner. The download source and
date of the original NASA files are not recorded here and should be added
by the project owner if known: `TODO (project owner)`.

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
