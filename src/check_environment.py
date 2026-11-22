"""Environment and raw-data check. Run from the project root:

    python -m src.check_environment            # full check
    python -m src.check_environment --skip-raw # skip the raw-data checks

Prints a report and exits with code 0 (all required checks passed)
or 1 (something required failed). Packages needed only in later
phases (streamlit, pytest, jupyter) produce warnings, not failures.
"""

import hashlib
import importlib
import importlib.util
import stat
import sys

from src import paths

TESTED_PYTHON = (3, 12)
REQUIRED_PACKAGES = ["numpy", "pandas", "matplotlib", "seaborn",
                     "scipy", "sklearn", "joblib"]
LATER_PACKAGES = ["streamlit", "pytest", "notebook"]


def sha256_of(path, chunk_size=1024 * 1024) -> str:
    """SHA-256 of a file, read in chunks so big files do not fill memory."""
    h = hashlib.sha256()
    with open(path, "rb") as f:          # "rb" = read-only binary
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def read_manifest(manifest_path):
    """Parse a sha256sum-style file into {relative_path: expected_hash}."""
    entries = {}
    for line in manifest_path.read_text().splitlines():
        if line.strip():
            digest, rel = line.split(maxsplit=1)
            entries[rel.strip().lstrip("*")] = digest
    return entries


def has_write_bits(path) -> bool:
    """True if ANY user/group/other write permission bit is set.

    We read the permission bits directly instead of os.access(), because
    os.access() always says "writable" when running as root/admin.
    """
    mode = path.stat().st_mode
    return bool(mode & (stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))


def check_python():
    v = sys.version_info
    ok = (v.major, v.minor) == TESTED_PYTHON
    note = "" if ok else f"  (WARNING: tested on {TESTED_PYTHON[0]}.{TESTED_PYTHON[1]})"
    print(f"Python {v.major}.{v.minor}.{v.micro}{note}")
    return True  # a different Python is a warning, not a failure


def check_packages():
    all_ok = True
    print("\nRequired packages:")
    for name in REQUIRED_PACKAGES:
        try:
            mod = importlib.import_module(name)
            print(f"  OK       {name:12s} {getattr(mod, '__version__', '?')}")
        except ImportError:
            print(f"  MISSING  {name}")
            all_ok = False
    print("\nPackages needed in later phases (warning only):")
    for name in LATER_PACKAGES:
        if importlib.util.find_spec(name) is None:
            print(f"  not installed  {name}")
        else:
            print(f"  installed      {name}")
    return all_ok


def check_raw_data():
    print("\nRaw data (checksum + read-only permission bits):")
    if not paths.CHECKSUM_MANIFEST.exists():
        print("  FAIL  data/raw/CHECKSUMS.sha256 not found")
        return False
    all_ok = True
    for rel, expected in read_manifest(paths.CHECKSUM_MANIFEST).items():
        f = paths.RAW_DIR / rel
        if not f.exists():
            print(f"  MISSING   {rel}   (place the file here, see data/raw/README.md)")
            all_ok = False
            continue
        checksum_ok = sha256_of(f) == expected
        readonly = not has_write_bits(f)
        print(f"  {'OK      ' if checksum_ok else 'MISMATCH'}  {rel}"
              f"   read-only: {'yes' if readonly else 'NO (run chmod 444)'}")
        all_ok = all_ok and checksum_ok and readonly
    return all_ok


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    results = [check_python(), check_packages()]
    if "--skip-raw" not in argv:
        results.append(check_raw_data())
    ok = all(results)
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
