"""Data file for the replay demo.

Writes dashboard/demo_predictions.csv with one row per labelled run:

  case, run, time, VB_measured, VB_estimated, DOC, feed, material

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

OUTPUT_COLUMNS = ["case", "run", "time", "VB_measured", "VB_estimated", "DOC", "feed", "material"]


def build_demo_table(oof, table, scheme="case", model="ridge", feature_set="all_21"):
    """Join held-out predictions with run info. Raises if the two do not line up."""
    sel = oof[(oof["scheme"] == scheme) & (oof["model"] == model) & (oof["feature_set"] == feature_set)]
    if len(sel) != len(table):
        raise AssertionError(f"Expected {len(table)} predictions, found {len(sel)}.")
    merged = table[["case", "run", "time", "VB", "DOC", "feed", "material"]].merge(
        sel[["case", "run", "pred"]], on=["case", "run"], how="inner", validate="one_to_one")
    if len(merged) != len(table):
        raise AssertionError("Predictions and runs do not match one-to-one.")
    merged["VB_estimated"] = np.clip(merged["pred"], 0, None)
    merged = merged.rename(columns={"VB": "VB_measured"})
    return merged[OUTPUT_COLUMNS].sort_values(["case", "run"]).reset_index(drop=True)


def main():
    table, _ = load_modelling_table()
    oof = pd.read_csv(paths.PROCESSED_DIR / "oof_predictions.csv")
    demo = build_demo_table(oof, table)
    out = paths.safe_output_path(paths.PROJECT_ROOT / "dashboard" / "demo_predictions.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    demo.to_csv(out, index=False)
    mae = float(np.abs(demo["VB_estimated"] - demo["VB_measured"]).mean())
    print(f"Wrote {out}  ({len(demo)} runs, {demo['case'].nunique()} cases)")
    print(f"Held-out MAE of these estimates: {mae:.4f} mm")
    print(demo.head(5).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
