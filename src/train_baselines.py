"""Phase 5: first model comparison under honest validation.

Run from the project root:   python -m src.train_baselines

Writes:
  data/processed/oof_predictions.csv   every run's out-of-fold prediction, per model
  reports/baseline_results.csv         one row per (scheme, feature set, model)
  reports/baseline_results.md          readable tables
  reports/pred_vs_measured_case.png / pred_vs_measured_condition.png

No hyperparameter tuning is done: models use sensible defaults with a fixed
random seed. With only 146 labelled runs, tuning would mostly fit noise.
"""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src import paths
from src.audit_data import md_table
from src.features import FEATURE_COLUMNS, PARAM_FEATURES, SENSOR_FEATURES
from src.validation import (SCHEMES, get_groups, leave_one_group_out_predictions,
                            load_modelling_table, per_group_mae, regression_metrics)

SEED = 42

_CURRENT = [f"{c}_{s}" for c in ("smcAC", "smcDC") for s in ("mean", "std", "p95")]
FEATURE_SETS = {
    "all_21": FEATURE_COLUMNS,
    "sensors_18": SENSOR_FEATURES,                       # no machining settings
    "current_6": _CURRENT,                               # motor current only
    "current_plus_settings_9": _CURRENT + PARAM_FEATURES,
}

# Benchmarks: NOT valid model inputs (decision B). They show how far "just counting
# runs or time" gets you, so we can tell what the sensors add.
BENCHMARKS = {"run_number_only": ["run"], "time_only": ["time"]}


def make_models():
    """Fresh, untrained models. Linear models are scaled inside the pipeline."""
    return {
        "linear": make_pipeline(StandardScaler(), LinearRegression()),
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "random_forest": RandomForestRegressor(n_estimators=300, random_state=SEED),
        "gradient_boosting": GradientBoostingRegressor(random_state=SEED),
    }


def run_experiments(table):
    """Return (results DataFrame, long out-of-fold predictions DataFrame)."""
    y = table["VB"].to_numpy(float)
    results, oof_rows = [], []

    def record(scheme, fset, name, pred):
        results.append({"scheme": scheme, "feature_set": fset, "model": name,
                        "n_runs": len(y), **regression_metrics(y, pred)})
        oof_rows.append(pd.DataFrame({
            "scheme": scheme, "feature_set": fset, "model": name,
            "case": table["case"].to_numpy(), "run": table["run"].to_numpy(),
            "VB": y, "pred": pred}))

    for scheme in SCHEMES:
        groups = get_groups(table, scheme)
        # 1) the dumbest possible model: always guess the training average
        X0 = np.zeros((len(y), 1))
        record(scheme, "none", "mean_baseline",
               leave_one_group_out_predictions(DummyRegressor(strategy="mean"), X0, y, groups))
        # 2) benchmarks that ignore the sensors
        for bname, cols in BENCHMARKS.items():
            record(scheme, "+".join(cols), bname,
                   leave_one_group_out_predictions(LinearRegression(), table[cols], y, groups))
        # 3) real models on each feature set
        for fset, cols in FEATURE_SETS.items():
            for mname, model in make_models().items():
                pred = leave_one_group_out_predictions(model, table[cols], y, groups)
                record(scheme, fset, mname, pred)
                print(f"  done: {scheme:9s} {fset:24s} {mname}")
    return pd.DataFrame(results), pd.concat(oof_rows, ignore_index=True)


def plot_pred_vs_measured(oof, scheme, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = [("mean_baseline", "none"), ("run_number_only", "run"), ("linear", "all_21"),
              ("ridge", "all_21"), ("random_forest", "all_21"), ("gradient_boosting", "all_21")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8), sharex=True, sharey=True)
    lim = float(oof["VB"].max()) * 1.05
    for ax, (m, fs) in zip(axes.ravel(), panels):
        d = oof[(oof["scheme"] == scheme) & (oof["model"] == m) & (oof["feature_set"] == fs)]
        ax.scatter(d["VB"], d["pred"], s=14, alpha=0.7)
        ax.plot([0, lim], [0, lim], "k--", lw=1)
        mae = float(np.abs(d["VB"] - d["pred"]).mean())
        ax.set_title(f"{m}  (MAE {mae:.3f} mm)")
        ax.set_xlabel("measured VB (mm)")
        ax.set_ylabel("predicted VB (mm)")
    fig.suptitle(f"Predicted vs measured wear, held-out by {scheme} (dashed = perfect)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


def format_markdown(results, per_case):
    L = ["# Baseline model results\n",
         "Errors are in mm of flank wear VB (lower is better). R2: 1 = perfect, 0 = no better than "
         "guessing the average, negative = worse than that. Every run is predicted by a model that "
         "never saw its case (scheme `case`) or its cutting condition (scheme `condition`, stricter).\n",
         "`run_number_only` and `time_only` are **benchmarks, not valid inputs**: they show what you "
         "get by simply counting runs, without any sensors. Models are untuned (defaults, seed "
         f"{SEED}).\n"]
    for scheme in SCHEMES:
        r = results[(results["scheme"] == scheme) & (results["feature_set"].isin(["none", "run", "time", "all_21"]))]
        r = r.sort_values("MAE")[["model", "feature_set", "MAE", "RMSE", "R2"]].round(3)
        L.append(f"## Held out by {scheme}: all 21 features vs benchmarks\n")
        L.append(md_table(r))
        L.append("")
        pivot = (results[(results["scheme"] == scheme) & results["feature_set"].isin(FEATURE_SETS)]
                 .pivot(index="model", columns="feature_set", values="MAE").round(3).reset_index())
        L.append(f"### MAE by feature set (held out by {scheme})\n")
        L.append(md_table(pivot))
        L.append("")
    L.append("## Where the best model errs (held out by case)\n")
    L.append(md_table(per_case.round(3)))
    L.append("\nCases with very few runs (e.g. case 6 has one) give noisy per-case numbers.\n")
    return "\n".join(L)


def main():
    table, n_dropped = load_modelling_table()
    print(f"Using {len(table)} usable runs ({n_dropped} excluded: unlabelled or no cut found).")
    print(f"Cases: {table['case'].nunique()} | conditions: {len(set(get_groups(table, 'condition')))}")
    results, oof = run_experiments(table)

    paths.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    paths.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    oof.to_csv(paths.safe_output_path(paths.PROCESSED_DIR / "oof_predictions.csv"), index=False)
    results.round(4).to_csv(paths.safe_output_path(paths.REPORTS_DIR / "baseline_results.csv"), index=False)

    main_rows = results[(results["scheme"] == "case") & (results["feature_set"] == "all_21")]
    best = main_rows.sort_values("MAE").iloc[0]["model"]
    best_pred = oof[(oof["scheme"] == "case") & (oof["model"] == best) & (oof["feature_set"] == "all_21")]
    per_case = per_group_mae(table, best_pred["pred"].to_numpy(), "case").rename(columns={"group": "case"})
    per_case.insert(0, "model", best)
    (paths.safe_output_path(paths.REPORTS_DIR / "baseline_results.md")
     ).write_text(format_markdown(results, per_case), encoding="utf-8")
    for scheme in SCHEMES:
        plot_pred_vs_measured(oof, scheme, paths.safe_output_path(
            paths.REPORTS_DIR / f"pred_vs_measured_{scheme}.png"))

    show = results[results["feature_set"].isin(["none", "run", "time", "all_21"])]
    print("\n=== RESULTS (MAE / RMSE in mm) ===")
    for scheme in SCHEMES:
        print(f"\nHeld out by {scheme}:")
        print(show[show["scheme"] == scheme].sort_values("MAE")[
            ["model", "feature_set", "MAE", "RMSE", "R2"]].round(3).to_string(index=False))
    print("\nWrote reports/baseline_results.md, baseline_results.csv, two PNG plots, "
          "and data/processed/oof_predictions.csv")


if __name__ == "__main__":
    main()
