"""Tool Condition Monitor: Streamlit dashboard, version 3.

Run from the project folder:   streamlit run dashboard\\app_v3.py

Tabs: Overview (what needs attention, with suggested actions), Fleet history, Tool detail,
How accurate is it?, and Under the hood (calibration playground, raw sensor view).

All logic lives in src/dashboard_logic.py and src/dashboard_charts.py (tested). This file
only wires it to the page. The first four tabs need only dashboard/demo_predictions.csv.
The sensor view also needs data/raw/nasa_original/mill.mat and is skipped if it is missing.
If an interactive chart cannot be built, a static version is shown instead.
"""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import dashboard_charts as dc  # noqa: E402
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


def show_chart(build, fallback):
    """Show an interactive chart; if it cannot be built, show the static fallback figure."""
    try:
        chart = build()
        st.altair_chart(chart)
    except Exception as exc:  # noqa: BLE001  (any problem -> fall back, never crash the page)
        st.caption(f"The interactive chart is not available here ({type(exc).__name__}); showing a static version.")
        st.pyplot(fallback())


def pct(value):
    return "n/a" if pd.isna(value) else f"{value:.0f}%"


st.title("Tool Condition Monitor: CNC milling")
st.caption(
    "Replay of recorded lab data (NASA milling dataset, one machine). Estimates come from a model that never saw "
    "the tool being shown. Status limits are examples, to be confirmed with the project guide. "
    "Suggested actions follow simple rules defined by the project team; they are decision support, not orders."
)

try:
    df = load_data(str(DATA_PATH))
except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Unable to load the demo data: {exc}")
    st.info("Expected file: dashboard/demo_predictions.csv with columns case, run, VB_measured, VB_estimated.")
    st.stop()

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Settings (examples)")
watch = st.sidebar.slider("Watch limit (mm)", 0.01, 2.00, dl.DEFAULT_WATCH, 0.01)
replace = st.sidebar.slider("Replace limit (mm)", 0.02, 3.00, dl.DEFAULT_REPLACE, 0.01)
margin = st.sidebar.slider("Confirm-by-measuring margin (mm)", 0.00, 0.30, dl.DEFAULT_MARGIN, 0.01)
st.sidebar.caption("The NASA dataset gives no wear limit, so the limits are placeholders. The margin is the "
                   "distance from the Replace limit within which the estimate is too close to call without "
                   f"a measurement (typical error of the estimate: about {dl.TYPICAL_ERROR_MM:.1f} mm).")
if replace <= watch:
    st.sidebar.error("The Replace limit must be greater than the Watch limit.")
    st.stop()

cases = sorted(int(c) for c in df["case"].unique())
n_tools = len(cases)
tool_label = lambda c: f"Tool {c}"  # noqa: E731

tab_over, tab_fleet, tab_detail, tab_acc, tab_hood = st.tabs(
    ["Overview", "Fleet history", "Tool detail", "How accurate is it?", "Under the hood"])

# ================================================================ OVERVIEW
with tab_over:
    st.subheader("What needs attention")
    max_run = int(df["run"].max())
    step = st.slider("Replay: show every tool at this run number", 1, max_run, min(6, max_run), key="ov_step")
    actions = dl.action_table(df, step, watch, replace, margin)
    st.info(dl.shift_summary(actions, n_tools, step))

    if not actions.empty:
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Replace now", int((actions["Suggested action"] == "Replace now").sum()))
        c2.metric("Confirm by measuring", int((actions["Confirm first?"] == "Yes").sum()))
        c3.metric("Plan a tool change", int((actions["Suggested action"] == "Plan a tool change").sum()))
        c4.metric("Keep running", int((actions["Suggested action"] == "Keep running").sum()))
        c5.metric("No data yet", n_tools - len(actions))

        st.markdown("#### Suggested action list (most urgent first)")
        shown = actions.drop(columns=["_priority"])
        try:
            config = {
                "Wear vs Replace limit (%)": st.column_config.ProgressColumn(
                    "Wear vs Replace limit (%)", min_value=0, max_value=200, format="%d"),
                "Trend": st.column_config.LineChartColumn("Estimated wear so far", y_min=0),
                "Why": st.column_config.TextColumn("Why", width="large"),
            }
            st.dataframe(shown, hide_index=True, column_config=config)
        except Exception:  # noqa: BLE001  (older or different Streamlit: plain table)
            st.dataframe(shown.drop(columns=["Trend"]), hide_index=True)
        st.download_button("Download this action list (CSV)",
                           data=shown.drop(columns=["Trend"]).to_csv(index=False).encode("utf-8"),
                           file_name=f"maintenance_actions_run_{step}.csv", mime="text/csv")

        left, right = st.columns([3, 2])
        with left:
            st.markdown("#### Suggested next steps")
            urgent = actions[actions["_priority"] <= 4].head(5)
            if urgent.empty:
                st.write("No tool needs action at this run.")
            for _, row in urgent.iterrows():
                confirm = row["Confirm first?"] == "Yes"
                steps_text = "\n".join(f"- {s}" for s in dl.checklist_for(row["Suggested action"], confirm))
                st.markdown(f"**Tool {row['Tool']}: {row['Suggested action']}**"
                            + (" (confirm first)" if confirm else "") + "\n" + steps_text)
            st.caption("Generic steps; adapt them to your own shop's procedure.")
        with right:
            st.markdown("#### Recent alerts")
            log = dl.alert_log(df, step, watch, replace)
            if log.empty:
                st.write("No alerts yet.")
            else:
                st.dataframe(log.tail(12).iloc[::-1], hide_index=True)
    st.caption("Each tool is shown at its latest recorded run up to the selected run number. Only runs with a "
               "measured wear value are in the data. Different tools wear at different speeds, so tools are at "
               "different stages at the same run number.")

# ================================================================ FLEET HISTORY
with tab_fleet:
    st.subheader("Fleet history")
    st.write("Every tool and every measured run on one picture. Hover for details. Blank cells mean no wear "
             "measurement was taken at that run.")
    f1, f2, f3 = st.columns(3)
    mode = f1.radio("Colour by", list(dc.MODES), key="fleet_mode")
    material_filter = f2.selectbox("Show", ["All tools", "Cast iron only", "Steel only"], key="fleet_material")
    group = f3.checkbox("Group tools by cutting conditions", value=True, key="fleet_group")

    fdf = df
    if material_filter != "All tools" and "material" in df.columns:
        fdf = df[df["material"] == (1 if material_filter.startswith("Cast") else 2)]
    long = dl.fleet_long(fdf, watch, replace)
    order = dl.fleet_order(long, group)
    max_run_all = int(df["run"].max())
    show_chart(lambda: dc.fleet_heatmap(long, order, mode, max_run_all),
               lambda: dl.plot_fleet_heatmap(long, order, mode, max_run_all))

    agree = dl.status_agreement(fdf, watch, replace)
    g1, g2, g3 = st.columns(3)
    g1.metric("Same status from estimate and measurement", f"{agree['same']} of {agree['n']}")
    g2.metric("Early alerts (estimate higher)", agree["early"])
    g3.metric("Late alerts (estimate lower)", agree["late"])
    st.caption("Grouping puts the two replicate tools of each cutting condition next to each other. 'Where they "
               "disagree' shows runs where the status from the estimate differs from the status from the measured "
               "wear: an early alert is a cautious mistake, a late alert is the dangerous one. All at the example limits.")

# ================================================================ TOOL DETAIL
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
    info = dl.action_for(estimate, watch, replace, margin,
                         now["dc_ceiling_share"] if "dc_ceiling_share" in cdf.columns else None,
                         now["n_corrupt_ignored"] if "n_corrupt_ignored" in cdf.columns else None)

    if "material" in cdf.columns and "DOC" in cdf.columns and "feed" in cdf.columns:
        st.caption(f"Cutting conditions: {dl.MATERIAL_NAMES.get(int(cdf['material'].iloc[0]), 'unknown')}, "
                   f"depth of cut {cdf['DOC'].iloc[0]:g} mm, feed {cdf['feed'].iloc[0]:g} mm/rev.")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Estimated wear", f"{estimate:.3f} mm")
    m2.metric("Measured wear", "not measured" if pd.isna(measured) else f"{float(measured):.3f} mm")
    m3.metric("Status", status)
    m4.metric("Suggested action", info["action"])
    banner = {"Replace now": st.error, "Plan a tool change": st.warning, "Keep running": st.success}[info["action"]]
    banner(f"{info['action'].upper()}: {info['reason']}")
    with st.expander("Suggested steps"):
        for s in dl.checklist_for(info["action"], info["confirm"]):
            st.markdown(f"- {s}")
        st.caption("Generic steps; adapt them to your own shop's procedure.")

    st.pyplot(dl.plot_tool_detail(cdf, upto, watch, replace))
    st.write(dl.crossing_text(cdf, upto, replace, "Replace"))
    st.write(dl.crossing_text(cdf, upto, watch, "Watch"))
    st.caption("The blue band is the typical error of the estimate, not a guarantee.")

    with st.expander("Run-by-run table"):
        hist = cdf[cdf["run"] <= upto][["run", "VB_measured", "VB_estimated"]].copy()
        hist["Error (estimate - measured, mm)"] = hist["VB_estimated"] - hist["VB_measured"]
        hist["Status from estimate"] = [dl.status_for(v, watch, replace) for v in hist["VB_estimated"]]
        hist = hist.rename(columns={"run": "Run", "VB_measured": "Measured (mm)", "VB_estimated": "Estimated (mm)"})
        st.dataframe(hist.round(3), hide_index=True)

# ================================================================ HOW ACCURATE
with tab_acc:
    st.subheader("How accurate is it?")
    checked = df[df["VB_measured"].notna()]
    mae = float((checked["VB_estimated"] - checked["VB_measured"]).abs().mean())
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Typical error of the estimate", f"{mae:.3f} mm")
    a2.metric("Guessing the average", "0.200 mm")
    a3.metric("Counting runs only (no sensors)", "0.168 mm")
    a4.metric("Runs checked", len(checked))
    st.caption("Every estimate was made by a model that had never seen that tool. The two comparison figures come "
               "from the project's model comparison (held out by case) and use the same kind of test.")

    st.markdown("#### Estimated against measured wear (every run)")
    show_chart(lambda: dc.accuracy_scatter(df, watch, replace), lambda: dl.plot_accuracy_scatter(df, watch, replace))
    st.caption("Points on the dashed line would be perfect. Dotted lines mark the example limits. "
               "Heavily worn tools (above about 0.8 mm) are underestimated.")

    st.markdown("#### Error by wear level")
    levels = dl.error_by_level(df)
    e1, e2 = st.columns(2)
    with e1:
        st.dataframe(levels, hide_index=True)
    with e2:
        st.bar_chart(levels, x="Wear level (mm)", y="Typical error (mm)")
    st.caption("Bias is the average of (estimate - measured); a negative value means underestimating. "
               "Estimates are clipped at zero, since wear cannot be negative.")

    st.markdown("#### Would the suggested actions have been right?")
    agree_all = dl.status_agreement(df, watch, replace)
    ev = dl.decision_evidence(df, watch, replace, margin)
    h1, h2, h3 = st.columns(3)
    h1.metric("Same status as the measurement", f"{agree_all['same']} of {agree_all['n']}")
    h2.metric("Early alerts", agree_all["early"])
    h3.metric("Late alerts", agree_all["late"])
    st.write(f"**Replace call.** {ev['flagged_replace']} runs were flagged Replace, and {ev['flagged_and_truly']} of "
             f"them really had measured wear at or above {replace:.2f} mm ({pct(ev['precision_pct'])}). Of the "
             f"{ev['truly_replace']} runs that really were at or above the limit, {ev['flagged_and_truly']} were "
             f"flagged ({pct(ev['recall_pct'])}).")
    st.write(f"**Wrong Replace calls.** {ev['wrong_total']} ({ev['false_alarms']} false alarms, {ev['misses']} "
             f"misses). {ev['wrong_within_margin']} of them ({pct(ev['wrong_covered_pct'])}) fall within the "
             f"{margin:.2f} mm margin, which flags {pct(ev['margin_share_pct'])} of all runs for a manual check.")
    st.caption("These numbers use the example limits and margin from the sidebar and describe the recorded runs "
               "of one machine. The model was not tuned to them. They are not a promise about other machines or tools.")

# ================================================================ UNDER THE HOOD
with tab_hood:
    tab_adapt, tab_sensor = st.tabs(["Adapt to a new machine", "Sensor view"])

    with tab_adapt:
        st.subheader("Adapt to a new machine")
        st.write("A model trained elsewhere can be slightly off on a new machine. Here a few runs with a measured "
                 "wear value are used to correct the estimates, and the error is checked only on the runs that were "
                 "NOT used for the correction.")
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
            gain = 100 * (1 - metrics["mae_after"] / metrics["mae_before"])
            st.success(f"With these {k} measured run(s) the error on the other runs fell by {gain:.0f}%.")
        elif metrics["mae_after"] > metrics["mae_before"] + 1e-9:
            loss = 100 * (metrics["mae_after"] / metrics["mae_before"] - 1)
            st.warning(f"With these {k} measured run(s) the error on the other runs rose by {loss:.0f}%.")
        else:
            st.info("The correction did not change the error.")
        st.pyplot(dl.plot_calibration(cal_df, chosen))
        st.caption("The same correction tested in the project report (a shrunken straight-line fit on the model's "
                   "output). Averaged over the 8 tools with at least 8 measured runs, it helped only from about 3 to 5 "
                   "measured runs, and with 1 or 2 it often made things worse. Here the 'new machine' is a different "
                   "tool of the same machine, not a real second machine.")

    with tab_sensor:
        st.subheader("Sensor view")
        if not RAW_MAT.exists():
            st.info("The raw NASA file (data/raw/nasa_original/mill.mat) is not on this computer, so the raw "
                    "signals cannot be shown. The other views work without it.")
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
                    st.caption("Signals as recorded; the README does not give their units. The model uses only the "
                               "part after the cut starts and ignores corrupted readings. The estimate shown is the "
                               "held-out prediction from the demo data file.")

with st.expander("What this demo is, and what it is not"):
    st.markdown(
        "- A replay of recorded lab data from one machine (NASA milling dataset), not a live factory feed.\n"
        f"- Estimates are held-out predictions: made by a model that never saw that tool. Typical error about "
        f"{dl.TYPICAL_ERROR_MM:.1f} mm; the model underestimates tools worn beyond about 0.8 mm.\n"
        "- The Watch and Replace limits are examples; the dataset gives no wear limit.\n"
        "- Suggested actions come from simple rules defined by the project team and have not been validated in a "
        "workshop. They support a decision; they do not make it.\n"
        "- The calibration view uses real differences between tools on the same machine. It is not a test on a "
        "second machine.\n"
        "- It estimates current wear after a run. It does not forecast remaining tool life."
    )
