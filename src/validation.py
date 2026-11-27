"""Phase 4: honest validation.

The golden rule: a model is never tested on a run whose case it saw in training.
Runs from the same case are the same tool wearing down, so they look alike;
mixing them between train and test would make the scores look better than they are.

Two schemes (both "leave one group out"):
  "case"       : hold out one whole case at a time (16 folds).
  "condition"  : hold out one whole cutting condition at a time (8 folds). Each
                 condition (depth of cut, feed, material) was run twice, in two
                 different cases, so this is STRICTER: the model has never seen
                 those settings at all.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import LeaveOneGroupOut

from src import paths
from src.features import FEATURE_COLUMNS

SCHEMES = ("case", "condition")


def load_modelling_table(path=None):
    """Read features.csv and keep the usable runs (measured VB and a detected cut).

    Returns (table, n_dropped). Nothing is dropped silently: the caller gets the count.
    """
    path = paths.PROCESSED_DIR / "features.csv" if path is None else path
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m src.features` first.")
    full = pd.read_csv(path)
    table = full[full["usable"]].reset_index(drop=True)
    if table[FEATURE_COLUMNS].isna().any().any():
        raise ValueError("Usable runs contain missing feature values.")
    return table, len(full) - len(table)


def condition_label(table):
    """One label per cutting condition, e.g. 'DOC1.5_feed0.5_mat1'."""
    return ("DOC" + table["DOC"].astype(str) + "_feed" + table["feed"].astype(str)
            + "_mat" + table["material"].astype(str))


def get_groups(table, scheme):
    if scheme == "case":
        return table["case"].to_numpy()
    if scheme == "condition":
        return condition_label(table).to_numpy()
    raise ValueError(f"Unknown scheme {scheme!r}; use one of {SCHEMES}")


def leave_one_group_out_predictions(model, X, y, groups):
    """Out-of-fold predictions: every run is predicted by a model that never saw its group.

    A fresh copy of `model` is trained in every fold, so any preprocessing inside
    it (e.g. scaling) is learned from the training runs only.
    """
    X, y, groups = np.asarray(X, dtype=float), np.asarray(y, dtype=float), np.asarray(groups)
    pred = np.full(len(y), np.nan)
    for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
        overlap = set(groups[train_idx]) & set(groups[test_idx])
        if overlap:                                    # safety net; should never trigger
            raise AssertionError(f"Group leakage between train and test: {overlap}")
        fold_model = clone(model).fit(X[train_idx], y[train_idx])
        pred[test_idx] = fold_model.predict(X[test_idx])
    if np.isnan(pred).any():
        raise AssertionError("Some runs were never predicted.")
    return pred


def regression_metrics(y_true, y_pred):
    """MAE and RMSE in mm (same unit as VB); R2 is unitless (1 = perfect, 0 = no better than the mean)."""
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)),
    }


def per_group_mae(table, y_pred, scheme):
    """MAE for each held-out group, with how many runs it has."""
    df = pd.DataFrame({"group": get_groups(table, scheme), "VB": table["VB"].to_numpy(),
                       "abs_err": np.abs(table["VB"].to_numpy() - np.asarray(y_pred))})
    out = df.groupby("group").agg(n_runs=("VB", "size"), mean_VB=("VB", "mean"),
                                  MAE=("abs_err", "mean")).reset_index()
    return out
