"""Central definition of project paths, plus a guard that protects raw data.

Why this file exists
--------------------
Every other module should import paths from here instead of typing
"data/raw/..." strings. That gives us ONE place to change a path, and ONE
place to enforce the rule "project code never writes into data/raw/".
"""

from pathlib import Path

# This file lives at <project>/src/paths.py, so the project root is two
# levels up. resolve() makes the path absolute and follows symlinks.
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Raw files (READ ONLY - see data/raw/README.md)
NASA_MAT = RAW_DIR / "nasa_original" / "mill.mat"
NASA_README_PDF = RAW_DIR / "nasa_original" / "Readme.pdf"
CLEAN_CSV = RAW_DIR / "provided_cleaned" / "clean_milling_data.csv"
CHECKSUM_MANIFEST = RAW_DIR / "CHECKSUMS.sha256"


def is_inside_raw(path) -> bool:
    """True if `path` is data/raw itself or anything below it.

    Paths are resolved first, so tricks like "data/processed/../raw/x"
    or a symlink pointing into raw/ are still detected.
    """
    resolved = Path(path).resolve()
    return resolved == RAW_DIR.resolve() or RAW_DIR.resolve() in resolved.parents


def safe_output_path(path) -> Path:
    """Return `path` unchanged if it is safe to WRITE to, else raise.

    Use this on every output path before saving anything:

        df.to_csv(safe_output_path(PROCESSED_DIR / "features.csv"))

    Raises PermissionError if the path is inside data/raw/.
    """
    p = Path(path)
    if is_inside_raw(p):
        raise PermissionError(
            f"Refusing to write to raw data folder: {p}. "
            "Write to data/processed/ instead."
        )
    return p
