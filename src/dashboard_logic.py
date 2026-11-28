"""Logic and figures for the monitoring dashboard (dashboard/app_v2.py).

Everything that can be tested lives here, with no Streamlit in it. The app file only
wires these functions to the page.

All wear numbers come from dashboard/demo_predictions.csv, whose estimates are the
HELD-OUT predictions (made by a model that never saw that tool), clipped at 0.
The status thresholds are EXAMPLES: the dataset documentation gives no wear limit.
"""

import numpy as np
import pandas as pd

from src.calibration import calibrate

REQUIRED_COLUMNS = ["case", "run", "VB_measured", "VB_estimated"]
MATERIAL_NAMES = {1: "cast iron", 2: "steel"}           # from the NASA README, Table 2
DEFAULT_WATCH = 0.20                                     # example, to be confirmed
DEFAULT_REPLACE = 0.30                                   # example, to be confirmed
TYPICAL_ERROR_MM = 0.097                                 # held-out MAE of the estimates

ACTIONS = {"OK": "Keep running", "Watch": "Plan a tool change soon",
           "Replace": "Change the tool now", "No data yet": "-"}
ICONS = {"OK": "\U0001F7E2 OK", "Watch": "\U0001F7E0 Watch",
         "Replace": "\U0001F534 Replace", "No data yet": "\u26AA no data yet"}

CHANNEL_NAMES = {"smcAC": "AC motor\ncurrent", "smcDC": "DC motor\ncurrent",
                 "vib_table": "Table\nvibration", "vib_spindle": "Spindle\nvibration",
                 "AE_table": "Table\nacoustic emission", "AE_spindle": "Spindle\nacoustic emission"}


# --------------------------------------------------------------------------
# Data and status rules
# --------------------------------------------------------------------------
def load_demo_data(path):
    """Read and validate the demo CSV. Raises FileNotFoundError or ValueError."""
    if not path.exists():
        raise FileNotFoundError(f"Could not find the demo data: {path}")
    data = pd.read_csv(path)
    missing = set(REQUIRED_COLUMNS) - set(data.columns)
    if missing:
        raise ValueError("CSV is missing column(s): " + ", ".join(sorted(missing)))
    for col in REQUIRED_COLUMNS:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=["case", "run", "VB_estimated"])
    if data.empty:
        raise ValueError("The demo CSV has no usable rows.")
    data["case"] = data["case"].astype(int)
    return data.sort_values(["case", "run"]).reset_index(drop=True)


def status_for(value, watch, replace):
    """'OK', 'Watch' or 'Replace' for an estimated wear value (mm)."""
    if replace <= watch:
        raise ValueError("The Replace threshold must be greater than the Watch threshold.")
    if value >= replace:
        return "Replace"
    if value >= watch:
        return "Watch"
    return "OK"


def first_crossing(case_df, column, level, upto=None):
    """First run where `column` reaches `level` (optionally only up to run `upto`), else None."""
    d = case_df if upto is None else case_df[case_df["run"] <= upto]
    hit = d[d[column] >= level]
    return None if hit.empty else int(hit["run"].iloc[0])


def crossing_text(case_df, upto, level, label):
    """One plain sentence comparing when the estimate and the measurement reached a limit."""
    est = first_crossing(case_df, "VB_estimated", level, upto)
    meas = first_crossing(case_df, "VB_measured", level, upto)
    head = f"{label} limit ({level:.2f} mm): "
    if est is None and meas is None:
        return head + "not reached yet by the estimate or by the measured wear."
    if est is not None and meas is not None:
        return head + f"the estimate reached it at run {est}; measured wear reached it at run {meas}."
    if est is not None:
        return head + f"the estimate reached it at run {est}; measured wear has not reached it yet."
    return head + f"measured wear reached it at run {meas}; the estimate has not reached it yet."


def tool_board(df, upto_run, watch, replace):
    """One row per tool (case): its status at run `upto_run` (last recorded run up to then)."""
    rows = []
    for case, full in df.groupby("case"):
        first = full.iloc[0]
        row = {"Tool": int(case),
               "Material": (MATERIAL_NAMES.get(int(first["material"]), "unknown")
                            if "material" in full.columns and pd.notna(first["material"]) else ""),
               "Depth of cut (mm)": first["DOC"] if "DOC" in full.columns else np.nan,
               "Feed (mm/rev)": first["feed"] if "feed" in full.columns else np.nan}
        g = full[full["run"] <= upto_run].sort_values("run")
        if g.empty:
            row.update({"Runs measured": 0, "Latest run": np.nan, "Estimated wear (mm)": np.nan,
                        "Measured wear (mm)": np.nan, "Status": "No data yet"})
        else:
            last = g.iloc[-1]
            row.update({"Runs measured": len(g), "Latest run": int(last["run"]),
                        "Estimated wear (mm)": round(float(last["VB_estimated"]), 3),
                        "Measured wear (mm)": (round(float(last["VB_measured"]), 3)
                                               if pd.notna(last["VB_measured"]) else np.nan),
                        "Status": status_for(float(last["VB_estimated"]), watch, replace)})
        row["Action"] = ACTIONS[row["Status"]]
        rows.append(row)
    return pd.DataFrame(rows)


def status_counts(board):
    return {s: int((board["Status"] == s).sum()) for s in ("OK", "Watch", "Replace", "No data yet")}


# --------------------------------------------------------------------------
# Calibration playground (same correction as src/calibration.py)
# --------------------------------------------------------------------------
def spread_runs(runs, k):
    """k runs spread evenly across the tool's life."""
    runs = list(runs)
    if k <= 0:
        return []
    if k >= len(runs):
        return runs
    idx = np.floor((np.arange(k) + 0.5) * len(runs) / k).astype(int)
    return [runs[i] for i in idx]


def earliest_runs(runs, k):
    """The first k runs (what you would have measured soonest on a new machine)."""
    return list(runs)[:max(k, 0)]


def calibrate_case(case_df, calibration_runs, mode="linear"):
    """Correct a tool's estimates using the runs in `calibration_runs` that have measured wear.

    Returns (DataFrame with VB_calibrated, dict with MAE before/after on the OTHER runs).
    """
    out = case_df.copy().reset_index(drop=True)
    out["VB_calibrated"] = out["VB_estimated"]
    used = out["run"].isin(list(calibration_runs)) & out["VB_measured"].notna()
    evaluation = ~used & out["VB_measured"].notna()
    if used.any():
        fixed = calibrate(out.loc[used, "VB_estimated"].to_numpy(float),
                          out.loc[used, "VB_measured"].to_numpy(float),
                          out["VB_estimated"].to_numpy(float), mode)
        out["VB_calibrated"] = np.clip(fixed, 0, None)
    n_eval = int(evaluation.sum())
    if n_eval:
        meas = out.loc[evaluation, "VB_measured"]
        before = float((out.loc[evaluation, "VB_estimated"] - meas).abs().mean())
        after = float((out.loc[evaluation, "VB_calibrated"] - meas).abs().mean())
    else:
        before = after = float("nan")
    return out, {"n_calibration": int(used.sum()), "n_evaluation": n_eval,
                 "mae_before": before, "mae_after": after}


# --------------------------------------------------------------------------
# Raw-signal helpers (only used when the raw data file is present)
# --------------------------------------------------------------------------
def run_index(runs):
    """{(case, run): run dict} from audit_data.load_mat_runs output."""
    return {(r["case"], r["run"]): r for r in runs}


def cut_info(run):
    """(start of the cut or -1, boolean mask of corrupted readings) for one raw run."""
    from src.audit_data import corrupt_mask
    from src.features import find_engagement_start
    mask = corrupt_mask(run["signals"])
    return find_engagement_start(run["signals"]["smcDC"], ~mask), mask


# --------------------------------------------------------------------------
# Figures (matplotlib Figure objects; nothing here touches pyplot or the screen)
# --------------------------------------------------------------------------
def plot_tool_detail(case_df, upto_run, watch, replace, show_band=True):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 4.4))
    ax = fig.subplots()
    all_vals = case_df[["VB_estimated", "VB_measured"]].to_numpy(float)
    top = max(float(np.nanmax(all_vals)), replace * 1.25) * 1.05
    ax.axhspan(0, watch, color="#2e7d32", alpha=0.10, lw=0)
    ax.axhspan(watch, replace, color="#ef6c00", alpha=0.13, lw=0)
    ax.axhspan(replace, top, color="#c62828", alpha=0.10, lw=0)
    ax.axhline(watch, ls="--", lw=1, color="#ef6c00")
    ax.axhline(replace, ls="--", lw=1, color="#c62828")
    x0, x1 = case_df["run"].min() - 0.5, case_df["run"].max() + 0.5
    ax.text(x1, watch, f"Watch {watch:.2f}  ", ha="right", va="bottom", fontsize=8, color="#ef6c00")
    ax.text(x1, replace, f"Replace {replace:.2f}  ", ha="right", va="bottom", fontsize=8, color="#c62828")

    hist = case_df[case_df["run"] <= upto_run]
    if show_band and not hist.empty:
        est = hist["VB_estimated"].to_numpy(float)
        ax.fill_between(hist["run"], np.clip(est - TYPICAL_ERROR_MM, 0, None), est + TYPICAL_ERROR_MM,
                        color="#1565c0", alpha=0.15, lw=0,
                        label=f"typical error of the estimate (about {TYPICAL_ERROR_MM:.1f} mm)")
    ax.plot(hist["run"], hist["VB_estimated"], "-o", color="#1565c0", ms=4, label="Estimated wear (model)")
    meas = hist[hist["VB_measured"].notna()]
    ax.plot(meas["run"], meas["VB_measured"], "s", color="black", ms=5, label="Measured wear (microscope)")
    crossing = first_crossing(case_df, "VB_estimated", replace, upto_run)
    if crossing is not None:
        ax.axvline(crossing, color="#c62828", lw=1, alpha=0.6)
        ax.text(crossing, top * 0.97, f" estimate reaches Replace (run {crossing})",
                color="#c62828", fontsize=8, va="top")
    ax.set_xlim(x0, x1)
    ax.set_ylim(0, top)
    ax.set_xticks(sorted(case_df["run"].unique()))
    ax.set_xlabel("Run number (only runs with a measured wear value are in the data)")
    ax.set_ylabel("Flank wear VB (mm)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def plot_calibration(cal_df, calibration_runs):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(9, 4.2))
    ax = fig.subplots()
    ax.plot(cal_df["run"], cal_df["VB_estimated"], "--o", color="#9e9e9e", ms=4,
            label="Estimate before calibration")
    ax.plot(cal_df["run"], cal_df["VB_calibrated"], "-o", color="#1565c0", ms=4,
            label="Estimate after calibration")
    ax.plot(cal_df["run"], cal_df["VB_measured"], "s", color="black", ms=5, label="Measured wear")
    used = cal_df[cal_df["run"].isin(list(calibration_runs)) & cal_df["VB_measured"].notna()]
    if not used.empty:
        ax.plot(used["run"], used["VB_measured"], "*", color="#c62828", ms=16,
                label="Measured runs used for calibration")
    ax.set_xticks(sorted(cal_df["run"].unique()))
    ax.set_xlabel("Run number")
    ax.set_ylabel("Flank wear VB (mm)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    return fig


def plot_signals(signals, start, mask, title=""):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10, 7))
    axes = fig.subplots(len(CHANNEL_NAMES), 1, sharex=True)
    bad = np.flatnonzero(mask)
    for ax, (channel, name) in zip(axes, CHANNEL_NAMES.items()):
        y = np.asarray(signals[channel], dtype=float).copy()
        y[mask] = np.nan                                  # corrupted readings are not drawn
        ax.plot(y, lw=0.5, color="#1565c0")
        if start >= 0:
            ax.axvspan(0, start, color="grey", alpha=0.2, lw=0)
            ax.axvline(start, color="#c62828", lw=1)
        if bad.size:
            lo, hi = ax.get_ylim()
            ax.vlines(bad, lo, hi, color="#c62828", alpha=0.25, lw=0.5)
            ax.set_ylim(lo, hi)
        ax.set_ylabel(name, fontsize=7)
        ax.tick_params(labelsize=7)
    axes[-1].set_xlabel("Sample number within the run   (grey = idle before the cut; red line = detected start of cut; "
                        "red ticks = corrupted readings, ignored)", fontsize=8)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    return fig
