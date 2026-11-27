"""Phase 3: turn each run (thousands of sensor readings) into ONE row of numbers.

Decisions (approved by the project owner):
  A. 21 features: for each of the 6 sensors the mean, standard deviation and
     95th percentile of the readings during the cut, plus the 3 machining
     settings (DOC, feed, material).
  B. Run number and time are NOT features (wear rises with run number in every
     case, so they would let a model "count runs" instead of reading sensors).
     They are kept in the table as plain columns, only for benchmarks and plots.
  C. Corrupted readings (see audit_data.corrupt_mask) are ignored; the rest of
     the run is still used. The number ignored is recorded in the table.

The "cut" starts where the DC motor current rises clearly above its idle level.
Everything before that point is idle and is left out of the features.

The same function (features_for_run) is used for training and for predicting on
new runs, so the two can never drift apart.

Run from the project root:   python -m src.features
Writes data/processed/features.csv (never writes into data/raw/).
"""

import numpy as np
import pandas as pd

from src import paths
from src.audit_data import CHANNELS, corrupt_mask, load_mat_runs

# --- Settings for finding the start of the cut (my choices; units of the
# --- signal are not documented, so these are in the signal's own units) ------
IDLE_SAMPLES = 200      # the first 200 readings are used to measure the idle level
ENGAGE_MARGIN = 0.5     # the cut starts when DC current exceeds idle level by this much...
ENGAGE_SUSTAIN = 50     # ...and stays above it for this many readings in a row

STATS = ("mean", "std", "p95")
SENSOR_FEATURES = [f"{c}_{s}" for c in CHANNELS for s in STATS]
PARAM_FEATURES = ["DOC", "feed", "material"]
FEATURE_COLUMNS = SENSOR_FEATURES + PARAM_FEATURES          # the 21 model inputs

# Kept in the table but NEVER used as model inputs.
META_COLUMNS = ["case", "run", "time", "VB", "has_VB", "usable",
                "n_samples", "n_corrupt", "engagement_found",
                "engagement_start", "n_used"]


def find_engagement_start(dc, ok):
    """Index where the cut begins, or -1 if it cannot be found.

    dc : DC motor current readings of one run.
    ok : boolean array, True where the reading is NOT corrupted.
    """
    idle = dc[:IDLE_SAMPLES][ok[:IDLE_SAMPLES]]
    if idle.size == 0 or len(dc) < ENGAGE_SUSTAIN:
        return -1
    baseline = np.median(idle)
    above = (dc > baseline + ENGAGE_MARGIN) & ok
    streak = np.convolve(above.astype(int), np.ones(ENGAGE_SUSTAIN, dtype=int), mode="valid")
    hits = np.flatnonzero(streak == ENGAGE_SUSTAIN)
    return int(hits[0]) if hits.size else -1


def features_for_run(run):
    """All table columns for one run (a dict as made by audit_data.load_mat_runs)."""
    signals = run["signals"]
    bad = corrupt_mask(signals)
    ok = ~bad
    start = find_engagement_start(signals["smcDC"], ok)

    if start >= 0:
        use = ok.copy()
        use[:start] = False
        n_used = int(use.sum())
    else:
        use, n_used = None, 0

    has_vb = bool(np.isfinite(run["VB"]))
    row = {
        "case": run["case"], "run": run["run"], "time": run["time"],
        "VB": run["VB"], "has_VB": has_vb,
        "usable": has_vb and n_used > 0,
        "n_samples": int(bad.size), "n_corrupt": int(bad.sum()),
        "engagement_found": start >= 0, "engagement_start": start, "n_used": n_used,
    }
    for c in CHANNELS:
        if n_used > 0:
            x = signals[c][use]
            row[f"{c}_mean"] = float(x.mean())
            row[f"{c}_std"] = float(x.std())            # population std (ddof=0)
            row[f"{c}_p95"] = float(np.percentile(x, 95))
        else:
            row[f"{c}_mean"] = row[f"{c}_std"] = row[f"{c}_p95"] = np.nan
    for p in PARAM_FEATURES:
        row[p] = run[p]
    return row


def build_feature_table(runs):
    """One row per run, columns = META_COLUMNS + FEATURE_COLUMNS."""
    rows = [features_for_run(r) for r in runs]
    return pd.DataFrame(rows)[META_COLUMNS + FEATURE_COLUMNS]


def main():
    runs = load_mat_runs(paths.NASA_MAT)
    table = build_feature_table(runs)
    paths.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.safe_output_path(paths.PROCESSED_DIR / "features.csv")
    table.to_csv(out, index=False)

    found = table[table["engagement_found"]]
    print(f"Runs: {len(table)} | labelled: {int(table['has_VB'].sum())} | "
          f"usable for modelling (labelled + cut found): {int(table['usable'].sum())}")
    nf = table[~table["engagement_found"]][["case", "run"]].values.tolist()
    print(f"Cut start NOT found in: {nf if nf else 'none'}")
    print(f"Cut start index: min {found['engagement_start'].min()}, "
          f"median {int(found['engagement_start'].median())}, max {found['engagement_start'].max()}")
    ign = table[table["n_corrupt"] > 0][["case", "run", "n_corrupt", "n_used"]]
    print("Runs where corrupted readings were ignored (case, run, n_corrupt, n_used):")
    print(ign.to_string(index=False))
    print(f"Features per run: {len(FEATURE_COLUMNS)}")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
