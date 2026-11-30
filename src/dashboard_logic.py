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


# ==========================================================================
# Round 1 additions: suggested actions, alerts, evidence, fleet history
# ==========================================================================
DEFAULT_MARGIN = 0.10          # "confirm by measuring" band around the Replace limit (mm)
HIGH_WEAR_NOTE_FROM = 0.8      # the model tends to underestimate beyond this (see error analysis)
CEILING_NOTE_FROM = 0.05       # share of the cut with DC current at its ceiling worth a note

PRIORITY_LABELS = {1: "1 - Act now", 2: "2 - Confirm, then act", 3: "3 - Confirm",
                   4: "4 - Plan", 5: "5 - No action"}
STATUS_RANK = {"OK": 0, "Watch": 1, "Replace": 2}
AGREEMENT_LABELS = ("Same", "Estimate earlier (early alert)", "Estimate later (late alert)")


def with_labels(df):
    """Copy of the demo table with Tool and Material columns for display."""
    out = df.copy()
    out["Tool"] = out["case"].astype(int)
    if "material" in out.columns:
        out["Material"] = out["material"].map(lambda m: MATERIAL_NAMES.get(int(m), "unknown")
                                              if pd.notna(m) else "")
    else:
        out["Material"] = ""
    return out


def action_for(estimate, watch, replace, margin=DEFAULT_MARGIN, ceiling_share=None, n_corrupt=None):
    """Suggested action for one tool, from simple transparent rules.

    Primary action follows the status (Replace now / Plan a tool change / Keep running).
    `confirm` is True when the estimate lies within `margin` of the Replace limit: the
    estimate's typical error could put the true wear on the other side of the limit, so
    the tool should be measured before the decision is made.
    """
    status = status_for(estimate, watch, replace)
    confirm = abs(estimate - replace) < margin
    action = {"Replace": "Replace now", "Watch": "Plan a tool change", "OK": "Keep running"}[status]
    if action == "Replace now":
        priority = 2 if confirm else 1
    elif action == "Plan a tool change":
        priority = 3 if confirm else 4
    else:
        priority = 5

    if status == "Replace":
        text = f"Estimated wear {estimate:.2f} mm is at or above the Replace limit ({replace:.2f} mm)."
    elif status == "Watch":
        text = (f"Estimated wear {estimate:.2f} mm is above the Watch limit ({watch:.2f} mm) "
                f"but below the Replace limit ({replace:.2f} mm).")
    else:
        text = f"Estimated wear {estimate:.2f} mm is below the Watch limit ({watch:.2f} mm)."
    if confirm:
        text += (f" It is within {margin:.2f} mm of the Replace limit, so confirm by measuring the tool "
                 "before deciding.")
    notes = []
    if estimate >= HIGH_WEAR_NOTE_FROM:
        notes.append("above about 0.8 mm the model tends to underestimate, so the real wear is probably higher")
    if ceiling_share is not None and pd.notna(ceiling_share) and ceiling_share >= CEILING_NOTE_FROM:
        notes.append(f"the DC current sat at its ceiling for {ceiling_share:.0%} of the cut, and estimates "
                     "are a little less accurate in such runs")
    if n_corrupt is not None and pd.notna(n_corrupt) and n_corrupt > 0:
        notes.append(f"{int(n_corrupt)} corrupted sensor readings were ignored")
    if notes:
        text += " Note: " + "; ".join(notes) + "."
    return {"action": action, "confirm": bool(confirm), "priority": priority, "reason": text}


def checklist_for(action, confirm):
    """Generic suggested steps. To be adapted to a shop's own procedure."""
    steps = []
    if confirm:
        steps.append("Measure the flank wear (VB) of this tool before deciding: the estimate is close to the limit.")
    if action == "Replace now":
        steps += ["Change the cutting insert at the next safe stop.",
                  "Measure the flank wear (VB) of the removed insert and record it with the run number.",
                  "Keep that measurement: measured values are what a recalibration needs."]
    elif action == "Plan a tool change":
        steps += ["Schedule a tool change at the next convenient stop.",
                  "Check this tool again after the next run."]
    else:
        steps += ["No action needed now.", "Check this tool again after the next run."]
    return steps


def action_table(df, upto_run, watch, replace, margin=DEFAULT_MARGIN):
    """One row per tool with data up to `upto_run`, sorted most urgent first."""
    d = with_labels(df)
    rows = []
    for case, full in d.groupby("case"):
        g = full[full["run"] <= upto_run].sort_values("run")
        if g.empty:
            continue
        last = g.iloc[-1]
        est = float(last["VB_estimated"])
        info = action_for(est, watch, replace, margin,
                          last["dc_ceiling_share"] if "dc_ceiling_share" in g.columns else None,
                          last["n_corrupt_ignored"] if "n_corrupt_ignored" in g.columns else None)
        rows.append({
            "Priority": PRIORITY_LABELS[info["priority"]],
            "Tool": int(case),
            "Material": last["Material"],
            "Suggested action": info["action"],
            "Confirm first?": "Yes" if info["confirm"] else "",
            "Latest run": int(last["run"]),
            "Estimated wear (mm)": round(est, 3),
            "Measured wear (mm)": round(float(last["VB_measured"]), 3) if pd.notna(last["VB_measured"]) else np.nan,
            "Wear vs Replace limit (%)": round(100 * est / replace, 0),
            "Trend": [round(float(v), 3) for v in g["VB_estimated"]],
            "Why": info["reason"],
            "_priority": info["priority"],
        })
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out = out.sort_values(["_priority", "Estimated wear (mm)"], ascending=[True, False]).reset_index(drop=True)
    return out


def shift_summary(actions, n_tools, upto_run):
    """One plain sentence about the current picture."""
    if actions.empty:
        return f"At run {upto_run}: no tool has a recorded run yet."
    n_now = int((actions["Suggested action"] == "Replace now").sum())
    n_confirm = int((actions["Confirm first?"] == "Yes").sum())
    n_plan = int((actions["Suggested action"] == "Plan a tool change").sum())
    n_ok = int((actions["Suggested action"] == "Keep running").sum())
    no_data = n_tools - len(actions)
    text = (f"At run {upto_run}: {n_now} of {n_tools} tools at or above the Replace limit, "
            f"{n_plan} to plan a change for, {n_ok} fine; {n_confirm} should be measured to confirm.")
    if no_data:
        text += f" {no_data} tool(s) have no recorded run yet."
    return text


def alert_log(df, upto_run, watch, replace):
    """Events up to `upto_run`: the first time each tool's estimate reached each limit."""
    events = []
    for case, g in df.groupby("case"):
        g = g[g["run"] <= upto_run].sort_values("run")
        for level, name in ((watch, "Watch"), (replace, "Replace")):
            hit = g[g["VB_estimated"] >= level]
            if not hit.empty:
                first = hit.iloc[0]
                events.append({"Run": int(first["run"]), "Tool": int(case),
                               "Event": f"Estimate reached the {name} limit ({level:.2f} mm)",
                               "Estimated wear (mm)": round(float(first["VB_estimated"]), 3)})
    out = pd.DataFrame(events, columns=["Run", "Tool", "Event", "Estimated wear (mm)"])
    return out.sort_values(["Run", "Tool"]).reset_index(drop=True)


def _rank(values, watch, replace):
    values = np.asarray(values, dtype=float)
    return np.where(values >= replace, 2, np.where(values >= watch, 1, 0))


def status_agreement(df, watch, replace):
    """How often the status from the estimate equals the status from the measured wear."""
    d = df[df["VB_measured"].notna()]
    est, meas = _rank(d["VB_estimated"], watch, replace), _rank(d["VB_measured"], watch, replace)
    n = len(d)
    same, early, late = int((est == meas).sum()), int((est > meas).sum()), int((est < meas).sum())
    return {"n": n, "same": same, "early": early, "late": late,
            "pct_same": (100 * same / n) if n else float("nan")}


def decision_evidence(df, watch, replace, margin=DEFAULT_MARGIN):
    """Evidence about the Replace call at the current limits, from the held-out estimates."""
    d = df[df["VB_measured"].notna()]
    n = len(d)
    est_r = d["VB_estimated"].to_numpy(float) >= replace
    meas_r = d["VB_measured"].to_numpy(float) >= replace
    near = np.abs(d["VB_estimated"].to_numpy(float) - replace) < margin
    wrong = est_r != meas_r
    flagged, truly = int(est_r.sum()), int(meas_r.sum())
    both = int((est_r & meas_r).sum())
    out = {"n": n, "flagged_replace": flagged, "flagged_and_truly": both, "truly_replace": truly,
           "false_alarms": int((est_r & ~meas_r).sum()), "misses": int((~est_r & meas_r).sum()),
           "wrong_total": int(wrong.sum()), "wrong_within_margin": int((wrong & near).sum()),
           "runs_within_margin": int(near.sum())}
    out["precision_pct"] = 100 * both / flagged if flagged else float("nan")
    out["recall_pct"] = 100 * both / truly if truly else float("nan")
    out["margin_share_pct"] = 100 * out["runs_within_margin"] / n if n else float("nan")
    out["wrong_covered_pct"] = (100 * out["wrong_within_margin"] / out["wrong_total"]
                                if out["wrong_total"] else float("nan"))
    return out


LEVEL_BINS = [-0.01, 0.2, 0.4, 0.6, 0.8, 99.0]
LEVEL_LABELS = ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8+"]    # sort correctly as text


def error_by_level(df):
    """Typical error and bias by true wear level (held-out estimates)."""
    d = df[df["VB_measured"].notna()].copy()
    d["err"] = d["VB_estimated"] - d["VB_measured"]
    d["level"] = pd.cut(d["VB_measured"], LEVEL_BINS, labels=LEVEL_LABELS)
    out = d.groupby("level", observed=True).agg(
        n_runs=("err", "size"), bias=("err", "mean"),
        MAE=("err", lambda s: float(np.abs(s).mean()))).reset_index()
    out.columns = ["Wear level (mm)", "Runs", "Bias (mm)", "Typical error (mm)"]
    return out.round(3)


def fleet_long(df, watch, replace):
    """One row per (tool, run) with statuses and agreement, for the fleet history view."""
    d = with_labels(df)
    parts = []
    for c in ("DOC", "feed"):
        if c not in d.columns:
            d[c] = np.nan
    d["label"] = [f"Tool {int(t)}" + (f" | {m}" if m else "") +
                  (f" | DOC {doc:g} | feed {fe:g}" if pd.notna(doc) and pd.notna(fe) else "")
                  for t, m, doc, fe in zip(d["Tool"], d["Material"], d["DOC"], d["feed"])]
    est_rank = _rank(d["VB_estimated"], watch, replace)
    names = np.array(["OK", "Watch", "Replace"])
    d["estimate"] = d["VB_estimated"]
    d["measured"] = d["VB_measured"]
    d["est_status"] = names[est_rank]
    has_meas = d["VB_measured"].notna().to_numpy()
    meas_rank = _rank(d["VB_measured"].fillna(0), watch, replace)
    d["meas_status"] = np.where(has_meas, names[meas_rank], "No measurement")
    agreement = np.where(est_rank == meas_rank, AGREEMENT_LABELS[0],
                         np.where(est_rank > meas_rank, AGREEMENT_LABELS[1], AGREEMENT_LABELS[2]))
    d["agreement"] = np.where(has_meas, agreement, "No measurement")
    return d[["Tool", "label", "Material", "run", "estimate", "measured", "est_status",
              "meas_status", "agreement"]].reset_index(drop=True)


def fleet_order(long_df, group_by_condition):
    """Row order (list of labels). Grouping puts the two replicate tools of a condition together."""
    info = long_df.drop_duplicates("Tool")[["Tool", "label", "Material"]].copy()
    if group_by_condition:
        info["cond"] = info["label"].str.split(" \\| ", n=1).str[1].fillna("")
        info = info.sort_values(["cond", "Tool"])
    else:
        info = info.sort_values("Tool")
    return info["label"].tolist()


# --------------------------------------------------------------------------
# Static fallback figures (used if an interactive chart cannot be built)
# --------------------------------------------------------------------------
def plot_fleet_heatmap(long_df, order, mode, max_run):
    from matplotlib.colors import ListedColormap
    from matplotlib.figure import Figure
    if mode == "Where they disagree":
        field, cats = "agreement", list(AGREEMENT_LABELS)
        colors = ["#cfd8dc", "#ef6c00", "#c62828"]
    elif mode == "Status from the measured wear":
        field, cats, colors = "meas_status", ["OK", "Watch", "Replace"], ["#2e7d32", "#ef6c00", "#c62828"]
    else:
        field, cats, colors = "est_status", ["OK", "Watch", "Replace"], ["#2e7d32", "#ef6c00", "#c62828"]
    matrix = np.full((len(order), max_run), np.nan)
    row_of = {label: i for i, label in enumerate(order)}
    for _, r in long_df.iterrows():
        if r["label"] in row_of and r[field] in cats and 1 <= r["run"] <= max_run:
            matrix[row_of[r["label"]], int(r["run"]) - 1] = cats.index(r[field])
    cmap = ListedColormap(colors).with_extremes(bad="white")
    fig = Figure(figsize=(11, max(3.5, 0.32 * len(order) + 1)))
    ax = fig.subplots()
    ax.imshow(matrix, aspect="auto", cmap=cmap, vmin=0, vmax=len(cats) - 1, interpolation="nearest")
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels(order, fontsize=7)
    ax.set_xticks(range(max_run))
    ax.set_xticklabels(range(1, max_run + 1), fontsize=7)
    ax.set_xlabel("Run number (blank = no measurement at that run)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(colors, cats)],
              loc="upper right", fontsize=7, framealpha=0.9)
    fig.tight_layout()
    return fig


def plot_accuracy_scatter(df, watch, replace):
    from matplotlib.figure import Figure
    d = with_labels(df)
    d = d[d["VB_measured"].notna()]
    lim = float(max(d["VB_measured"].max(), d["VB_estimated"].max())) * 1.05
    fig = Figure(figsize=(6.5, 6))
    ax = fig.subplots()
    for material, g in d.groupby("Material"):
        ax.scatter(g["VB_measured"], g["VB_estimated"], s=22, alpha=0.75, label=material or "unknown")
    ax.plot([0, lim], [0, lim], "k--", lw=1)
    for level, color in ((watch, "#ef6c00"), (replace, "#c62828")):
        ax.axhline(level, color=color, lw=0.8, ls=":")
        ax.axvline(level, color=color, lw=0.8, ls=":")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("Measured wear (mm)")
    ax.set_ylabel("Estimated wear (mm)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig
