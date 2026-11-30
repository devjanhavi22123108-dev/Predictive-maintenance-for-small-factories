"""Data file for the replay demo.

Writes dashboard/demo_predictions.csv with one row per labelled run:

  case, run, time, VB_measured, VB_estimated, DOC, feed, material,
  dc_ceiling_share, n_corrupt_ignored

The last two are data-quality columns: the share of the cut during which the DC motor
current sits at its ceiling, and how many corrupted sensor readings were ignored. They
need the raw data file; if it is missing they are left out and the file has only the
first eight columns (the dashboard works either way).

VB_estimated is the ridge model's HELD-OUT prediction: the model that produced it was
trained without ever seeing that run's case (held out by case). So the demo shows
predictions on tools the model has not seen, not a model replaying its own training data.
Estimates are forced to be at least 0.

Only the 146 runs with a measured VB are included (the other 21 have no measurement to
compare against). `time` has no documented unit.

Run (after src.features and src.train_baselines):   python -m src.demo_data
"""

import numpy as np
import pandas as pd

from src import paths
from src.validation import load_modelling_table

BASE_COLUMNS = ["case", "run", "time", "VB_measured", "VB_estimated", "DOC", "feed", "material"]
QUALITY_COLUMNS = ["dc_ceiling_share", "n_corrupt_ignored"]
OUTPUT_COLUMNS = BASE_COLUMNS          # kept under this name for older code and tests


def build_demo_table(oof, table, scheme="case", model="ridge", feature_set="all_21", quality=None):
    """Join held-out predictions with run info. Raises if the two do not line up.

    quality: optional table with case, run and the QUALITY_COLUMNS; adds those columns.
    """
    sel = oof[(oof["scheme"] == scheme) & (oof["model"] == model) & (oof["feature_set"] == feature_set)]
    if len(sel) != len(table):
        raise AssertionError(f"Expected {len(table)} predictions, found {len(sel)}.")
    merged = table[["case", "run", "time", "VB", "DOC", "feed", "material"]].merge(
        sel[["case", "run", "pred"]], on=["case", "run"], how="inner", validate="one_to_one")
    if len(merged) != len(table):
        raise AssertionError("Predictions and runs do not match one-to-one.")
    merged["VB_estimated"] = np.clip(merged["pred"], 0, None)
    merged = merged.rename(columns={"VB": "VB_measured"})
    columns = list(BASE_COLUMNS)
    if quality is not None:
        merged = merged.merge(quality[["case", "run"] + QUALITY_COLUMNS], on=["case", "run"],
                              how="left", validate="one_to_one")
        columns += QUALITY_COLUMNS
    return merged[columns].sort_values(["case", "run"]).reset_index(drop=True)


def main():
    table, _ = load_modelling_table()
    oof = pd.read_csv(paths.PROCESSED_DIR / "oof_predictions.csv")
    quality = None
    if paths.NASA_MAT.exists():
        from src.audit_data import load_mat_runs
        from src.error_analysis import add_saturation
        with_share = add_saturation(table, load_mat_runs(paths.NASA_MAT))
        quality = with_share.rename(columns={"sat": "dc_ceiling_share", "n_corrupt": "n_corrupt_ignored"})
    else:
        print("Raw data file not found: writing the file without the two quality columns.")
    demo = build_demo_table(oof, table, quality=quality)
    out = paths.safe_output_path(paths.PROJECT_ROOT / "dashboard" / "demo_predictions.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    demo.to_csv(out, index=False)
    mae = float(np.abs(demo["VB_estimated"] - demo["VB_measured"]).mean())
    print(f"Wrote {out}  ({len(demo)} runs, {demo['case'].nunique()} cases)")
    print(f"Held-out MAE of these estimates: {mae:.4f} mm")
    print(demo.head(5).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
