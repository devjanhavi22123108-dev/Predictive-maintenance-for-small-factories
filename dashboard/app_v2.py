"""Tool Condition Monitor: Streamlit dashboard, version 2.

Run from the project folder:   streamlit run dashboard\\app_v2.py

Four views: a board of all tools, one tool in detail, a playground that shows how a few
measured wear values can correct the model, and the raw sensor signals.

All logic lives in src/dashboard_logic.py (tested). This file only wires it to the page.
The first three views need only dashboard/demo_predictions.csv. The sensor view also
needs data/raw/nasa_original/mill.mat and is skipped politely if that file is missing.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import dashboard_logic as dl  # noqa: E402

DATA_PATH = PROJECT_ROOT / "dashboard" / "demo_predictions.csv"
RAW_MAT = PROJECT_ROOT / "data" / "raw" / "nasa_original" / "mill.mat"

st.set_page_config(page_title="Tool Condition Monitor", page_icon="⚙️", layout="wide")


@st.cache_data
def load_data(path_text: str) -> pd.DataFrame:
    return dl.load_demo_data(Path(path_text))


@st.cache_resource
def load_raw_runs(path_text: str):
    from src.audit_data import load_mat_runs
    return dl.run_index(load_mat_runs(Path(path_text)))


st.title("Tool Condition Monitor: CNC milling")
st.caption(
    "Replay of recorded lab data (NASA milling dataset, one machine). "
    "Estimates come from a model that never saw the tool being shown. "
    "Status limits are examples, to be confirmed with the project guide."
)

try:
    df = load_data(str(DATA_PATH))
except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Unable to load the demo data: {exc}")
    st.info("Expected file: dashboard/demo_predictions.csv with columns case, run, VB_measured, VB_estimated.")
    st.stop()

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Status limits (examples)")
watch = st.sidebar.slider("Watch limit (mm)", 0.01, 2.00, dl.DEFAULT_WATCH, 0.01)
replace = st.sidebar.slider("Replace limit (mm)", 0.02, 3.00, dl.DEFAULT_REPLACE, 0.01)
st.sidebar.caption("The NASA dataset does not give a wear limit. These values are placeholders, not engineering limits.")
if replace <= watch:
    st.sidebar.error("The Replace limit must be greater than the Watch limit.")
    st.stop()
st.sidebar.markdown(f"**Typical error of the estimate:** about {dl.TYPICAL_ERROR_MM:.1f} mm, "
                    "measured on tools the model had not seen.")

cases = sorted(int(c) for c in df["case"].unique())
tool_label = lambda c: f"Tool {c}"  # noqa: E731

tab_board, tab_detail, tab_adapt, tab_sensor = st.tabs(
    ["Tool board", "Tool detail", "Adapt to a new machine", "Sensor view"])

# ---------------------------------------------------------------- tool board
with tab_board:
    st.subheader("Tool board")
    st.write("Every tool at a glance: a status from the model's wear estimate and the suggested action. "
             "Move the slider to fast-forward the replay.")
    max_run = int(df["run"].max())
    step = st.slider("Replay: show every tool at this run number", 1, max_run, min(6, max_run))
    board = dl.tool_board(df, step, watch, replace)
    counts = dl.status_counts(board)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🟢 OK", counts["OK"])
    c2.metric("🟠 Watch", counts["Watch"])
    c3.metric("🔴 Replace", counts["Replace"])
    c4.metric("⚪ No data yet", counts["No data yet"])
    shown = board.copy()
    shown["Status"] = shown["Status"].map(dl.ICONS)
    st.dataframe(shown, hide_index=True, height=620)
    st.caption("Each row is a different cutting tool, shown at its latest recorded run up to the selected run number. "
               "Only runs with a measured wear value are in the data.")

# ---------------------------------------------------------------- tool detail
with tab_detail:
    st.subheader("Tool detail")
    case = st.selectbox("Tool", cases, key="detail_case", format_func=tool_label)
    cdf = df[df["case"] == case].sort_values("run").reset_index(drop=True)
    runs = cdf["run"].astype(int).tolist()
    if len(runs) > 1:
        upto = st.select_slider("Step through the runs", options=runs, value=runs[0], key="detail_run")
    else:
        upto = runs[0]
        st.caption("This tool has only one recorded run.")
    now = cdf[cdf["run"] == upto].iloc[-1]
    estimate = float(now["VB_estimated"])
    status = dl.status_for(estimate, watch, replace)
    measured = now["VB_measured"]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Estimated wear", f"{estimate:.3f} mm")
    m2.metric("Measured wear", "not measured" if pd.isna(measured) else f"{float(measured):.3f} mm")
    m3.metric("Status", status)
    m4.metric("Suggested action", dl.ACTIONS[status])

    if status == "Replace":
        st.error(f"REPLACE: the estimated wear is at or above the example Replace limit ({replace:.2f} mm).")
    elif status == "Watch":
        st.warning(f"WATCH: the estimated wear is at or above the example Watch limit ({watch:.2f} mm).")
    else:
        st.success(f"OK: the estimated wear is below the example Watch limit ({watch:.2f} mm).")

    st.pyplot(dl.plot_tool_detail(cdf, upto, watch, replace))
    st.write(dl.crossing_text(cdf, upto, replace, "Replace"))
    st.write(dl.crossing_text(cdf, upto, watch, "Watch"))
    st.caption("The blue band is the typical error of the estimate, not a guarantee. The model tends to "
               "underestimate heavily worn tools (above about 0.8 mm).")

# ---------------------------------------------------------------- calibration playground
with tab_adapt:
    st.subheader("Adapt to a new machine")
    st.write("A model trained elsewhere can be slightly off on a new machine. Here a few runs with a measured wear "
             "value are used to correct the estimates, and the error is checked only on the runs that were NOT "
             "used for the correction.")
    eligible = [c for c in cases if int((df["case"] == c).sum()) >= 5]
    case_a = st.selectbox("Tool to calibrate", eligible, key="adapt_case", format_func=tool_label)
    adf = df[df["case"] == case_a].sort_values("run").reset_index(drop=True)
    runs_a = adf["run"].astype(int).tolist()
    max_k = min(5, len(runs_a) - 2)
    k = st.slider("How many runs have a measured wear value? (k)", 0, max_k, min(3, max_k), key="adapt_k")
    which = st.radio("Which runs were measured?", ["Spread across the tool's life", "Only the earliest runs"],
                     horizontal=True, key="adapt_which")
    chosen = dl.spread_runs(runs_a, k) if which.startswith("Spread") else dl.earliest_runs(runs_a, k)
    cal_df, metrics = dl.calibrate_case(adf, chosen)

    a1, a2, a3 = st.columns(3)
    a1.metric("Error before calibration", f"{metrics['mae_before']:.3f} mm")
    a2.metric("Error after calibration", f"{metrics['mae_after']:.3f} mm",
              delta=f"{metrics['mae_after'] - metrics['mae_before']:+.3f} mm", delta_color="inverse")
    a3.metric("Runs used / checked", f"{metrics['n_calibration']} / {metrics['n_evaluation']}")

    if k == 0:
        st.info("No measured runs selected, so nothing is corrected.")
    elif metrics["mae_after"] < metrics["mae_before"] - 1e-9:
        pct = 100 * (1 - metrics["mae_after"] / metrics["mae_before"])
        st.success(f"With these {k} measured run(s) the error on the other runs fell by {pct:.0f}%.")
    elif metrics["mae_after"] > metrics["mae_before"] + 1e-9:
        pct = 100 * (metrics["mae_after"] / metrics["mae_before"] - 1)
        st.warning(f"With these {k} measured run(s) the error on the other runs rose by {pct:.0f}%.")
    else:
        st.info("The correction did not change the error.")

    st.pyplot(dl.plot_calibration(cal_df, chosen))
    st.caption("This is the same correction tested in the project report (a shrunken straight-line fit on the "
               "model's output). Averaged over the 8 tools with at least 8 measured runs, it helped only from about "
               "3 to 5 measured runs, and with 1 or 2 it often made things worse. Here the 'new machine' is a different "
               "tool of the same machine, not a real second machine.")

# ---------------------------------------------------------------- sensor view
with tab_sensor:
    st.subheader("Sensor view")
    if not RAW_MAT.exists():
        st.info("The raw NASA file (data/raw/nasa_original/mill.mat) is not on this computer, so the raw signals "
                "cannot be shown. The other views work without it.")
    else:
        raw = None
        try:
            raw = load_raw_runs(str(RAW_MAT))
        except Exception as exc:  # noqa: BLE001  (show any read problem on the page)
            st.error(f"Could not read the raw data file: {exc}")
        if raw is not None:
            case_s = st.selectbox("Tool", cases, key="sensor_case", format_func=tool_label)
            runs_s = df[df["case"] == case_s]["run"].astype(int).tolist()
            run_s = st.selectbox("Run", runs_s, key="sensor_run")
            key = (int(case_s), int(run_s))
            if key not in raw:
                st.warning("That run was not found in the raw file.")
            else:
                run = raw[key]
                start, mask = dl.cut_info(run)
                row = df[(df["case"] == case_s) & (df["run"] == run_s)].iloc[0]
                s1, s2, s3, s4 = st.columns(4)
                s1.metric("Cut starts at reading", "not found" if start < 0 else f"{start}")
                s2.metric("Corrupted readings ignored", f"{int(mask.sum())}")
                s3.metric("Estimated wear", f"{float(row['VB_estimated']):.3f} mm")
                s4.metric("Measured wear", "not measured" if pd.isna(row["VB_measured"])
                          else f"{float(row['VB_measured']):.3f} mm")
                st.pyplot(dl.plot_signals(run["signals"], start, mask, f"Tool {case_s}, run {run_s}"))
                st.caption("Signals as recorded; the README does not give their units. The model uses only the part "
                           "after the cut starts and ignores corrupted readings. The estimate shown is the held-out "
                           "prediction from the demo data file.")

with st.expander("What this demo is, and what it is not"):
    st.markdown(
        "- A replay of recorded lab data from one machine (NASA milling dataset), not a live factory feed.\n"
        f"- Estimates are held-out predictions: made by a model that never saw that tool. Typical error about "
        f"{dl.TYPICAL_ERROR_MM:.1f} mm; the model underestimates tools worn beyond about 0.8 mm.\n"
        "- The Watch and Replace limits are examples. The dataset gives no wear limit.\n"
        "- The calibration view uses real differences between tools on the same machine. It is not a test on a "
        "second machine.\n"
        "- It estimates current wear after a run. It does not forecast remaining tool life."
    )
