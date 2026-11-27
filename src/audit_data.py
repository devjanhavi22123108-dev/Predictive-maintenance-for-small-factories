"""Phase 1 data audit.

Checks the cleaned CSV against the original NASA file (mill.mat) and writes:
  - data/processed/run_table.csv   one row per run (metadata + quality flags)
  - reports/data_audit.md          a human-readable report

Run from the project root:

    python -m src.audit_data

This script only READS the raw data. Both outputs go through
paths.safe_output_path(), which refuses to write inside data/raw/.
It audits and reports; it does NOT delete or change any data.
"""

import numpy as np
import pandas as pd
import scipy.io as sio

from src import paths

CHANNELS = ["smcAC", "smcDC", "vib_table", "vib_spindle", "AE_table", "AE_spindle"]

# Any reading with |value| above this is treated as corrupted.
# Why 20? In the real data there are NO readings at all between 20 and 1000,
# so every cut-off in that range flags exactly the same samples. The README says
# the AE and vibration signals were kept within about +/-5 V; the largest
# plausible readings seen in the data are well below 20.
ABS_LIMIT = 20.0

# From the NASA README, Table 2.
MATERIAL_NAMES = {1: "cast iron", 2: "steel"}


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_mat_runs(mat_path):
    """Read mill.mat into a plain list of dicts (one per run).

    Each dict has: case, run, VB (NaN if not measured), time, DOC, feed,
    material, and signals = {channel_name: 1-D float array}.
    """
    mill = sio.loadmat(mat_path)["mill"][0]
    runs = []
    for r in mill:
        vb = np.asarray(r["VB"], dtype=float).ravel()
        runs.append({
            "case": int(r["case"].item()),
            "run": int(r["run"].item()),
            "VB": float(vb[0]) if vb.size and np.isfinite(vb[0]) else np.nan,
            "time": float(np.asarray(r["time"], dtype=float).ravel()[0]),
            "DOC": float(r["DOC"].item()),
            "feed": float(r["feed"].item()),
            "material": int(r["material"].item()),
            "signals": {c: np.asarray(r[c], dtype=float).ravel() for c in CHANNELS},
        })
    return runs


# --------------------------------------------------------------------------
# Corrupted-sample detection
# --------------------------------------------------------------------------
def corrupt_mask(signals, limit=ABS_LIMIT):
    """Boolean array, True at samples where ANY channel is corrupted.

    Corrupted = not finite (NaN/inf) or |value| > limit.
    """
    lengths = {len(a) for a in signals.values()}
    if len(lengths) != 1:
        raise ValueError(f"Channels have different lengths: {sorted(lengths)}")
    mask = None
    for arr in signals.values():
        bad = ~np.isfinite(arr) | (np.abs(arr) > limit)
        mask = bad if mask is None else (mask | bad)
    return mask


def build_run_table(runs, limit=ABS_LIMIT):
    """One row per run: metadata plus data-quality flags."""
    rows = []
    for r in runs:
        mask = corrupt_mask(r["signals"], limit)
        bad_idx = np.flatnonzero(mask)
        rows.append({
            "case": r["case"],
            "run": r["run"],
            "VB": r["VB"],
            "has_VB": bool(np.isfinite(r["VB"])),
            "time": r["time"],
            "DOC": r["DOC"],
            "feed": r["feed"],
            "material": r["material"],
            "n_samples": int(mask.size),
            "n_corrupt": int(bad_idx.size),
            "corrupt_first_idx": int(bad_idx[0]) if bad_idx.size else -1,
            "corrupt_last_idx": int(bad_idx[-1]) if bad_idx.size else -1,
        })
    return pd.DataFrame(rows)


def legit_range(runs, limit=ABS_LIMIT):
    """Min and max of each channel over samples NOT flagged as corrupted."""
    out = {}
    for c in CHANNELS:
        vals = []
        for r in runs:
            ok = ~corrupt_mask(r["signals"], limit)
            vals.append(r["signals"][c][ok])
        v = np.concatenate(vals)
        out[c] = (float(v.min()), float(v.max()))
    return out


# --------------------------------------------------------------------------
# Other checks
# --------------------------------------------------------------------------
def run_number_gaps(table):
    """{case: [run numbers missing between 1 and the case's highest run]}."""
    gaps = {}
    for case, d in table.groupby("case"):
        have = set(d["run"])
        missing = [n for n in range(1, max(have) + 1) if n not in have]
        if missing:
            gaps[int(case)] = missing
    return gaps


def vb_decreases(table):
    """Labelled runs where VB is LOWER than the previous labelled run of the same case."""
    out = []
    lab = table[table["has_VB"]].sort_values(["case", "run"])
    for case, d in lab.groupby("case"):
        prev = None
        for _, row in d.iterrows():
            if prev is not None and row["VB"] < prev["VB"] - 1e-9:
                out.append((int(case), int(prev["run"]), float(prev["VB"]),
                            int(row["run"]), float(row["VB"])))
            prev = row
    return out


def compare_csv_to_runs(df, runs):
    """Compare the cleaned CSV with the original runs, exactly.

    Returns a list of problem descriptions. An empty list means the CSV is
    identical to the original (for the columns it contains).
    """
    problems = []
    lengths = [len(next(iter(r["signals"].values()))) for r in runs]
    if len(df) != sum(lengths):
        return [f"row count differs: CSV has {len(df)}, original has {sum(lengths)}"]

    expected = {
        "case": np.concatenate([np.full(n, r["case"]) for r, n in zip(runs, lengths)]),
        "run": np.concatenate([np.full(n, r["run"]) for r, n in zip(runs, lengths)]),
        "sample_index": np.concatenate([np.arange(n) for n in lengths]),
        "VB": np.concatenate([np.full(n, r["VB"]) for r, n in zip(runs, lengths)]),
    }
    for c in CHANNELS:
        expected[c] = np.concatenate([r["signals"][c] for r in runs])

    for col, exp in expected.items():
        if col not in df.columns:
            problems.append(f"column missing from CSV: {col}")
        elif not np.array_equal(df[col].to_numpy(dtype=float), exp.astype(float), equal_nan=True):
            n_diff = int((~np.isclose(df[col].to_numpy(dtype=float), exp.astype(float),
                                      rtol=0, atol=0, equal_nan=True)).sum())
            problems.append(f"column {col} differs from the original in {n_diff} rows")
    return problems


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def md_table(df):
    """Tiny markdown table writer (avoids needing the 'tabulate' package)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(str(row[c]) for c in cols) + " |")
    return "\n".join(lines)


def case_summary(table):
    g = table.groupby("case").agg(
        runs=("run", "size"),
        labelled=("has_VB", "sum"),
        VB_min=("VB", "min"),
        VB_max=("VB", "max"),
        DOC=("DOC", "first"),
        feed=("feed", "first"),
        material=("material", "first"),
        corrupt_runs=("n_corrupt", lambda s: int((s > 0).sum())),
    ).reset_index()
    g["labelled"] = g["labelled"].astype(int)
    g["material"] = g["material"].map(MATERIAL_NAMES)
    return g.round(2)


def format_report(table, problems, ranges):
    n_runs = len(table)
    n_lab = int(table["has_VB"].sum())
    odd_len = table[table["n_samples"] != 9000]
    corrupt = table[table["n_corrupt"] > 0]
    zero_vb = table[table["has_VB"] & (table["VB"] == 0)]
    gaps = run_number_gaps(table)
    decs = vb_decreases(table)

    L = []
    L.append("# Data audit report\n")
    L.append("Generated by `python -m src.audit_data`. Compares the cleaned CSV with the "
             "original `mill.mat`. Nothing was changed or removed; this report only describes the data.\n")

    L.append("## 1. Headline numbers\n")
    L.append(f"- Runs: **{n_runs}**; with measured VB: **{n_lab}**; without: **{n_runs - n_lab}**")
    L.append(f"- Cases: **{table['case'].nunique()}**")
    L.append(f"- Total sensor rows: **{int(table['n_samples'].sum())}**")
    L.append(f"- Labelled runs per case: min **{int(table.groupby('case')['has_VB'].sum().min())}**, "
             f"max **{int(table.groupby('case')['has_VB'].sum().max())}**\n")

    L.append("## 2. Cleaned CSV versus original mill.mat\n")
    if problems:
        L.append("**Differences found:**\n")
        L += [f"- {p}" for p in problems]
    else:
        L.append("The CSV is **identical** to the original for every row and every column it contains "
                 "(case, run, sample_index, VB and the six sensor channels), compared exactly.")
    L.append("\nThe CSV does **not** contain `DOC`, `feed`, `material` or `time`; those come from "
             "`mill.mat` (see `data/processed/run_table.csv`).\n")

    L.append("## 3. Corrupted sensor readings\n")
    L.append(f"A reading is flagged if it is not finite or its absolute value exceeds {ABS_LIMIT:g}. "
             "In this data there are no readings between 20 and 1000, so the cut-off is unambiguous. "
             "These values exist in the original `mill.mat` too; the cleaning script did not remove them "
             "because it only dropped NaN and infinite values.\n")
    if len(corrupt):
        cols = ["case", "run", "has_VB", "n_samples", "n_corrupt", "corrupt_first_idx", "corrupt_last_idx"]
        L.append(md_table(corrupt[cols]))
    else:
        L.append("No corrupted readings found.")
    L.append("\nRange of readings that were NOT flagged (min .. max):\n")
    L.append(md_table(pd.DataFrame(
        [{"channel": c, "min": round(lo, 4), "max": round(hi, 4)} for c, (lo, hi) in ranges.items()])))
    L.append("")

    L.append("## 4. Odd run length\n")
    if len(odd_len):
        L.append(md_table(odd_len[["case", "run", "n_samples", "has_VB"]]))
        L.append("\nAll other runs have 9000 samples. The README does not mention this.\n")
    else:
        L.append("All runs have the same length.\n")

    L.append("## 5. Per-case summary\n")
    L.append(md_table(case_summary(table)))
    L.append("\nMaterial names come from the NASA README, Table 2.\n")

    L.append("## 6. Things to be aware of\n")
    L.append(f"- **Run numbers with gaps** (runs absent from the file, not just unlabelled): {gaps if gaps else 'none'}. "
             "The reason is not documented.")
    L.append(f"- **VB equal to exactly 0:** {len(zero_vb)} runs "
             f"({[(int(a), int(b)) for a, b in zero_vb[['case', 'run']].values]}). "
             "Whether 0 means a measured zero or a placeholder is not documented.")
    if decs:
        L.append("- **VB goes down between consecutive labelled runs** (case, earlier run, earlier VB, later run, later VB): "
                 f"{decs}. Possible measurement noise; the cause is not documented.")
    L.append("- **`time`** increases within each case and restarts for each case (README: "
             "'Duration of experiment (restarts for each case)'). Its unit is not documented.")
    L.append("- **Units of the sensor signals** are not documented in the README.\n")
    return "\n".join(L)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    print("Loading original mill.mat ...")
    runs = load_mat_runs(paths.NASA_MAT)
    table = build_run_table(runs)
    ranges = legit_range(runs)

    print("Loading cleaned CSV (exact float parsing, may take a little while) ...")
    df = pd.read_csv(paths.CLEAN_CSV, float_precision="round_trip")
    problems = compare_csv_to_runs(df, runs)

    paths.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    paths.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    table_path = paths.safe_output_path(paths.PROCESSED_DIR / "run_table.csv")
    report_path = paths.safe_output_path(paths.REPORTS_DIR / "data_audit.md")
    table.to_csv(table_path, index=False)
    report_path.write_text(format_report(table, problems, ranges), encoding="utf-8")

    print(f"\nRuns: {len(table)} | with VB: {int(table['has_VB'].sum())} | "
          f"runs with corrupted readings: {int((table['n_corrupt'] > 0).sum())}")
    print("CSV vs original:", "IDENTICAL" if not problems else f"{len(problems)} problem(s): {problems}")
    print(f"Wrote {table_path}")
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
