"""Final model: train once on all usable runs, save it, and predict from a new run.

The model is ridge regression on the 21 features (the best model in the case-held-out
comparison, chosen after seeing the results). Predictions are forced to be at least 0,
because wear cannot be negative (also decided after seeing the results).

IMPORTANT: this model is trained on ALL 146 labelled runs, so its error on those runs
says nothing about how well it will do on new data. The honest performance numbers are
the held-out ones in reports/baseline_results.md.

Training and prediction share the same feature code (features.features_for_run), so a
new run is processed exactly the way the training runs were.

Run:  python -m src.final_model      Writes models/ridge_final.joblib (not tracked by Git)
"""

import joblib
import numpy as np
import pandas as pd
import sklearn

from src import paths
from src.features import FEATURE_COLUMNS, features_for_run
from src.train_baselines import make_models
from src.validation import load_modelling_table

DEFAULT_MODEL_PATH = paths.MODELS_DIR / "ridge_final.joblib"


def train_final_model(table):
    """Fit ridge on every usable run. Returns a plain dict (the 'bundle')."""
    if table[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Training table contains missing feature values.")
    model = make_models()["ridge"].fit(table[FEATURE_COLUMNS], table["VB"].to_numpy(float))
    return {
        "model": model,
        "feature_columns": list(FEATURE_COLUMNS),
        "clip_min": 0.0,
        "n_training_runs": int(len(table)),
        "sklearn_version": sklearn.__version__,
    }


def save_bundle(bundle, path=DEFAULT_MODEL_PATH):
    out = paths.safe_output_path(path)        # refuses anything inside data/raw
    out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out)
    return out


def load_bundle(path=DEFAULT_MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.final_model` first.")
    return joblib.load(path)


def predict_from_features(bundle, features):
    """Predict VB (mm) for rows of a feature table. Column order does not matter."""
    cols = bundle["feature_columns"]
    X = features[cols]                         # raises KeyError if a column is missing
    if X.isna().any().any():
        raise ValueError("Features contain missing values; cannot predict.")
    return np.clip(bundle["model"].predict(X), bundle["clip_min"], None)


def predict_vb_for_run(bundle, run):
    """Predict from ONE raw run (a dict as made by audit_data.load_mat_runs).

    Uses exactly the same feature code as training. Raises ValueError if the start of
    the cut cannot be found, instead of returning a made-up number.
    """
    row = features_for_run(run)
    if not row["engagement_found"]:
        raise ValueError("Could not find the start of the cut in this run; no estimate made.")
    estimate = float(predict_from_features(bundle, pd.DataFrame([row]))[0])
    return {"VB_estimate": estimate, "n_readings_used": row["n_used"],
            "n_corrupt_ignored": row["n_corrupt"]}


def main():
    table, _ = load_modelling_table()
    bundle = train_final_model(table)
    out = save_bundle(bundle)
    fitted = predict_from_features(bundle, table)
    mae = float(np.abs(fitted - table["VB"].to_numpy(float)).mean())
    print(f"Trained on {bundle['n_training_runs']} runs; saved to {out}")
    print(f"In-sample MAE: {mae:.3f} mm  (error on the SAME runs it was trained on; "
          "this is NOT a performance estimate)")
    print("Honest estimate: held-out by case, clipped at 0 -> MAE about 0.097 mm "
          "(see reports/error_analysis.md)")


if __name__ == "__main__":
    main()
