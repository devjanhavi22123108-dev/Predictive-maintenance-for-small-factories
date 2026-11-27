"""Phase 6: where does the best model go wrong, and what might be the reason?

This is a POST-HOC analysis: we look at the results after they exist. Its findings
are explanations to check, not proven causes, and any fix based on it must be
reported as chosen after seeing the results.

Run from the project root (after src.features and src.train_baselines):

    python -m src.error_analysis

Writes reports/error_analysis.md and reports/error_analysis.png.
"""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error

from src import paths
from src.audit_data import corrupt_mask, load_mat_runs, md_table

# DC current readings at or above this are "at the ceiling". The largest genuine
# reading in the data is 9.9951 and the signal visibly flattens near 10 at high
# wear (units are not documented).
SATURATION_LEVEL = 9.9

WEAR_BINS = [-0.01, 0.2, 0.4, 0.6, 0.8, 5.0]
WEAR_LABELS = ["<=0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", ">0.8"]
CHECK_FEATURES = ["smcDC_mean", "smcAC_std", "smcAC_p95", "AE_table_mean",
                  "AE_spindle_p95", "vib_spindle_mean"]
MIN_RUNS_FOR_CORRELATION = 5


def saturation_fraction(dc_values):
    """Share of readings at the DC-current ceiling (NaN if there are no readings)."""
    dc_values = np.asarray(dc_values, dtype=float)
    if dc_values.size == 0:
        return float("nan")
    return float((dc_values >= SATURATION_LEVEL).mean())


def add_saturation(table, runs):
    """Add a `sat` column: saturation fraction of each run's cutting readings."""
    idx = {(r["case"], r["run"]): r for r in runs}
    fractions = []
    for _, row in table.iterrows():
        run = idx[(row["case"], row["run"])]
        ok = ~corrupt_mask(run["signals"])
        start = int(row["engagement_start"])
        fractions.append(saturation_fraction(run["signals"]["smcDC"][start:][ok[start:]]))
    out = table.copy()
    out["sat"] = fractions
    return out


def error_by_wear_level(df):
    """df needs VB, pred, sat. bias = mean(pred - VB); negative = underprediction."""
    d = df.copy()
    d["err"] = d["pred"] - d["VB"]
    d["abs_err"] = d["err"].abs()
    d["wear_level"] = pd.cut(d["VB"], WEAR_BINS, labels=WEAR_LABELS)
    out = d.groupby("wear_level", observed=True).agg(
        n_runs=("VB", "size"), bias=("err", "mean"),
        MAE=("abs_err", "mean"), mean_saturation=("sat", "mean")).reset_index()
    return out


def clip_effect(oof, scheme="case", feature_set="all_21", models=("ridge", "linear")):
    """MAE before/after forcing predictions to be >= 0 (wear cannot be negative)."""
    rows = []
    for m in models:
        d = oof[(oof["scheme"] == scheme) & (oof["model"] == m) & (oof["feature_set"] == feature_set)]
        rows.append({"model": m,
                     "MAE_before": mean_absolute_error(d["VB"], d["pred"]),
                     "MAE_after_clip": mean_absolute_error(d["VB"], np.clip(d["pred"], 0, None)),
                     "negative_predictions": int((d["pred"] < 0).sum())})
    return pd.DataFrame(rows)


def saturation_correlations(table, features=CHECK_FEATURES, heavy=0.7, light=0.05):
    """Spearman correlation of each feature with VB, in heavily vs lightly saturated runs."""
    groups = {f"heavily saturated (>= {heavy:.0%} at ceiling)": table[table["sat"] >= heavy],
              f"not saturated (< {light:.0%})": table[table["sat"] < light]}
    rows = []
    for f in features:
        row = {"feature": f}
        for label, sub in groups.items():
            ok = len(sub) >= MIN_RUNS_FOR_CORRELATION
            row[f"{label}"] = float(spearmanr(sub[f], sub["VB"])[0]) if ok else np.nan
        rows.append(row)
    sizes = {label: len(sub) for label, sub in groups.items()}
    return pd.DataFrame(rows), sizes


def plot_analysis(df, by_level, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    sc = ax[0].scatter(df["VB"], df["pred"], c=df["sat"], cmap="viridis", s=22)
    lim = float(df["VB"].max()) * 1.05
    ax[0].plot([0, lim], [0, lim], "k--", lw=1)
    ax[0].set_xlabel("measured VB (mm)")
    ax[0].set_ylabel("predicted VB (mm)")
    ax[0].set_title("Ridge, held out by case")
    fig.colorbar(sc, ax=ax[0], label="share of cut readings at DC ceiling")
    ax[1].bar(by_level["wear_level"].astype(str), by_level["MAE"])
    for i, (m, n) in enumerate(zip(by_level["MAE"], by_level["n_runs"])):
        ax[1].text(i, m, f"n={n}", ha="center", va="bottom")
    ax[1].set_xlabel("true wear level VB (mm)")
    ax[1].set_ylabel("MAE (mm)")
    ax[1].set_title("Error by wear level")
    fig.tight_layout()
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


def main():
    runs = load_mat_runs(paths.NASA_MAT)
    feats = pd.read_csv(paths.PROCESSED_DIR / "features.csv")
    feats = feats[feats["usable"]].reset_index(drop=True)
    oof = pd.read_csv(paths.PROCESSED_DIR / "oof_predictions.csv")
    rp = oof[(oof["scheme"] == "case") & (oof["model"] == "ridge") & (oof["feature_set"] == "all_21")]
    df = add_saturation(feats, runs).merge(
        rp[["case", "run", "pred"]], on=["case", "run"], how="inner")
    if len(df) != len(feats):
        raise AssertionError("Predictions and features do not line up.")

    by_level = error_by_wear_level(df)
    clip = clip_effect(oof)
    corr, sizes = saturation_correlations(df)
    n_sat = int((df["sat"] >= 0.05).sum())

    L = ["# Error analysis (post-hoc)\n",
         "Best model so far: ridge on all 21 features, held out by case. Everything here was "
         "examined after seeing the results, so treat the explanations as hypotheses, not proof.\n",
         "## 1. Error by true wear level\n",
         "`bias` = mean(predicted - measured); negative means the model underpredicts.\n",
         md_table(by_level.round(3)), "",
         "## 2. The DC current ceiling\n",
         f"In {n_sat} of {len(df)} runs at least 5% of the cutting readings of the DC motor current sit at "
         f"its ceiling (>= {SATURATION_LEVEL}). Spearman correlation of each feature with VB, by saturation:\n",
         md_table(corr.round(2)), "",
         "Group sizes: " + "; ".join(f"{k}: {v} runs" for k, v in sizes.items()) + ".\n",
         "Caution: small groups, correlations pooled across cases, and I have not checked whether the "
         "saturated runs share cutting settings. So this is consistent with information being lost at "
         "high current, but does not prove it. A second candidate explanation is that there are very few "
         "high-wear runs to learn from.\n",
         "## 3. Predictions below zero\n",
         "Wear cannot be negative, so predictions can be forced to be at least 0. This is a physical rule "
         "and has no fitted parameter, but it was chosen after seeing the results.\n",
         md_table(clip.round(4)), ""]
    (paths.safe_output_path(paths.REPORTS_DIR / "error_analysis.md")).write_text("\n".join(L), encoding="utf-8")
    plot_analysis(df, by_level, paths.safe_output_path(paths.REPORTS_DIR / "error_analysis.png"))

    print("Error by wear level:\n", by_level.round(3).to_string(index=False))
    print(f"\nRuns with >=5% of cut at DC ceiling: {n_sat} of {len(df)}")
    print("\nCorrelation with VB:\n", corr.round(2).to_string(index=False))
    print("\nClipping at zero:\n", clip.round(4).to_string(index=False))
    print("\nWrote reports/error_analysis.md and reports/error_analysis.png")


if __name__ == "__main__":
    main()
