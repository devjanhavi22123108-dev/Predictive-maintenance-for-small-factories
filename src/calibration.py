"""Phase 7: can a few measured VB values recalibrate the model for a new case?

Setting: the base model (ridge on the 21 features) is trained on the other 15 cases.
For a held-out case we then use k of its runs with MEASURED VB to correct the model's
predictions, and test on the case's remaining runs. Before and after are measured on
exactly the same remaining runs (a paired comparison).

Two scenarios:
  real             : signals unchanged. The "new machine" is just a new tool/cutting
                     conditions from the same machine. Real variation in the data.
  simulated_shift  : ARTIFICIAL sensor change (per-channel gain and offset applied to
                     the held-out case's features) to imitate a different sensor setup.
                     The size of the shift is an arbitrary choice made here, so this
                     only shows that the recalibration layer can absorb a simple shift.
                     It is NOT evidence about real second machines.

Calibration layer (two simple versions):
  offset : add the average error seen on the k runs.
  linear : fit  a + b * prediction  on the k runs (b is pulled toward 1 so it stays
           stable when k is tiny).

NOT done here: calibration from unlabelled readings only (no VB needed) and validation
on a real second machine. We have no second machine's data.

Run:  python -m src.calibration     Writes reports/calibration_results.(csv|md|png)
"""

import numpy as np
import pandas as pd

from src import paths
from src.audit_data import CHANNELS, md_table
from src.features import FEATURE_COLUMNS
from src.train_baselines import SEED, make_models
from src.validation import load_modelling_table

KS = (1, 2, 3, 5)
MODES = ("offset", "linear")
MIN_LABELLED = 8          # a case needs >= 8 labelled runs so every k leaves >= 3 test runs
N_DRAWS = 50              # random choices of calibration runs (and shifts) per case
GAIN_RANGE = (0.7, 1.3)   # simulated gain per channel
OFFSET_SD_FRACTION = 0.5  # simulated offset: up to +/- 0.5 x the channel's typical spread
SLOPE_SHRINK = 1.0        # strength of the pull of the slope b toward 1 (linear mode)


def shift_features(X, gains, offsets):
    """Apply a per-channel affine sensor change to the feature table.

    If a signal s becomes  gain*s + offset, then its mean and 95th percentile become
    gain*value + offset, and its standard deviation becomes gain*std.
    gains/offsets: dicts {channel: number}.
    """
    X = X.copy()
    for c in CHANNELS:
        g, o = gains[c], offsets[c]
        X[f"{c}_mean"] = g * X[f"{c}_mean"] + o
        X[f"{c}_std"] = g * X[f"{c}_std"]
        X[f"{c}_p95"] = g * X[f"{c}_p95"] + o
    return X


def calibrate(pred_k, y_k, pred_eval, mode):
    """Correct predictions using k runs with known VB. All results are clipped at 0 later."""
    pred_k, y_k, pred_eval = (np.asarray(a, dtype=float) for a in (pred_k, y_k, pred_eval))
    if mode == "offset":
        return pred_eval + np.mean(y_k - pred_k)
    if mode == "linear":
        A = np.column_stack([np.ones_like(pred_k), pred_k])
        penalty = SLOPE_SHRINK * np.diag([0.0, 1.0])          # do not penalise the offset
        target = A.T @ y_k + SLOPE_SHRINK * np.array([0.0, 1.0])  # pull slope toward 1
        a, b = np.linalg.solve(A.T @ A + penalty, target)
        return a + b * pred_eval
    raise ValueError(f"unknown mode {mode!r}")


def eligible_cases(table, min_labelled=MIN_LABELLED):
    counts = table.groupby("case").size()
    return sorted(int(c) for c in counts[counts >= min_labelled].index)


def evaluate_calibration(table, scenario, ks=KS, modes=MODES, n_draws=N_DRAWS, seed=SEED):
    """Rows of (case, k, mode, draw, MAE_before, MAE_after) for one scenario."""
    if scenario not in ("real", "simulated_shift"):
        raise ValueError(f"unknown scenario {scenario!r}")
    rng = np.random.default_rng(seed)
    y_all = table["VB"].to_numpy(float)
    spread = {c: float(table[f"{c}_mean"].std()) for c in CHANNELS}
    rows = []
    for case in eligible_cases(table):
        is_case = (table["case"] == case).to_numpy()
        model = make_models()["ridge"].fit(table.loc[~is_case, FEATURE_COLUMNS], y_all[~is_case])
        X_case = table.loc[is_case, FEATURE_COLUMNS]
        y_case = y_all[is_case]
        n = len(y_case)
        for draw in range(n_draws):
            X_used = X_case
            if scenario == "simulated_shift":
                gains = {c: rng.uniform(*GAIN_RANGE) for c in CHANNELS}
                offsets = {c: rng.uniform(-1, 1) * OFFSET_SD_FRACTION * spread[c] for c in CHANNELS}
                X_used = shift_features(X_case, gains, offsets)
            pred = np.clip(model.predict(X_used), 0, None)
            for k in ks:
                idx = rng.choice(n, size=k, replace=False)
                ev = np.setdiff1d(np.arange(n), idx)
                before = float(np.abs(pred[ev] - y_case[ev]).mean())
                for mode in modes:
                    fixed = np.clip(calibrate(pred[idx], y_case[idx], pred[ev], mode), 0, None)
                    rows.append({"scenario": scenario, "case": case, "k": k, "mode": mode,
                                 "draw": draw, "MAE_before": before,
                                 "MAE_after": float(np.abs(fixed - y_case[ev]).mean())})
    return pd.DataFrame(rows)


def summarise(results):
    """Average over draws within each case first, then over cases (each case counts once)."""
    per_case = (results.groupby(["scenario", "k", "mode", "case"])[["MAE_before", "MAE_after"]]
                .mean().reset_index())
    per_case["improved"] = per_case["MAE_after"] < per_case["MAE_before"]
    out = (per_case.groupby(["scenario", "k", "mode"])
           .agg(MAE_before=("MAE_before", "mean"), MAE_after=("MAE_after", "mean"),
                cases_improved=("improved", "sum"), n_cases=("case", "size")).reset_index())
    out["reduction_pct"] = 100 * (1 - out["MAE_after"] / out["MAE_before"])
    return out


def plot_summary(summary, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    titles = {"real": "Real: new case, same machine",
              "simulated_shift": "SIMULATED sensor shift (illustrative)"}
    for ax, scen in zip(axes, ("real", "simulated_shift")):
        d = summary[summary["scenario"] == scen]
        before = d.groupby("k")["MAE_before"].first()
        ax.plot([0] + list(before.index), [before.iloc[0]] + list(before.values), "k--", marker="o",
                label="no calibration (same test runs)")
        for mode in MODES:
            m = d[d["mode"] == mode].sort_values("k")
            ax.plot([0] + m["k"].tolist(), [before.iloc[0]] + m["MAE_after"].tolist(), marker="o", label=mode)
        ax.set_title(titles[scen])
        ax.set_xlabel("k = labelled runs used for calibration")
        ax.set_ylabel("MAE on remaining runs (mm)")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=90)
    plt.close(fig)


def format_markdown(summary, cases):
    L = ["# Calibration experiment\n",
         "Base model: ridge on 21 features, trained on the other cases. For each held-out case, k runs "
         "with measured VB are used to correct the predictions; MAE is measured on the case's remaining "
         "runs, before and after, on the SAME runs. Averaged over "
         f"{N_DRAWS} random choices of calibration runs, then over cases (each case counts once).\n",
         f"Cases used (at least {MIN_LABELLED} labelled runs): {cases} ({len(cases)} of 16).\n",
         "**Scenario `simulated_shift` is artificial.** Each channel gets a random gain between "
         f"{GAIN_RANGE[0]} and {GAIN_RANGE[1]} and an offset of up to {OFFSET_SD_FRACTION} x the channel's "
         "typical spread. These numbers are my choice; a real second machine could differ by more or less "
         "and in other ways. Treat that scenario as a test of the method, not as evidence about real machines.\n",
         "Not tested: calibration from unlabelled readings only, and any real second machine.\n"]
    for scen in ("real", "simulated_shift"):
        d = summary[summary["scenario"] == scen][
            ["k", "mode", "MAE_before", "MAE_after", "reduction_pct", "cases_improved", "n_cases"]]
        L.append(f"## Scenario: {scen}\n")
        L.append(md_table(d.sort_values(["k", "mode"]).round(3)))
        L.append("")
    L.append("`reduction_pct` is the drop in MAE relative to no calibration. `cases_improved` counts how many "
             "of the cases got better. With few cases and few runs per case, small differences are noise.\n")
    return "\n".join(L)


def main():
    table, _ = load_modelling_table()
    cases = eligible_cases(table)
    print(f"Cases with >= {MIN_LABELLED} labelled runs: {cases}")
    results = pd.concat([evaluate_calibration(table, s) for s in ("real", "simulated_shift")],
                        ignore_index=True)
    summary = summarise(results)

    paths.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    summary.round(4).to_csv(paths.safe_output_path(paths.REPORTS_DIR / "calibration_results.csv"), index=False)
    paths.safe_output_path(paths.REPORTS_DIR / "calibration_results.md").write_text(
        format_markdown(summary, cases), encoding="utf-8")
    plot_summary(summary, paths.safe_output_path(paths.REPORTS_DIR / "calibration_results.png"))

    show = summary[["scenario", "k", "mode", "MAE_before", "MAE_after", "reduction_pct", "cases_improved", "n_cases"]]
    print(show.sort_values(["scenario", "k", "mode"]).round(3).to_string(index=False))
    print("\nWrote reports/calibration_results.csv, .md and .png")


if __name__ == "__main__":
    main()
