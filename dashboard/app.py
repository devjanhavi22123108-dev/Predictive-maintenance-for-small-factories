from pathlib import Path

import pandas as pd
import streamlit as st


# Resolve the CSV from the repository root, regardless of the launch directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "dashboard" / "demo_predictions.csv"
st.set_page_config(
    page_title="CNC Tool Wear Demo",
    page_icon="⚙️",
    layout="wide",
)

st.title("CNC Tool Wear Prediction")
st.caption(
    "Replay of recorded lab data (NASA milling dataset). "
    "Estimates come from a model that never saw this tool."
)


@st.cache_data
def load_data(csv_path: Path) -> pd.DataFrame:
    if not csv_path.exists():
        raise FileNotFoundError(f"Could not find the dataset: {csv_path}")

    data = pd.read_csv(csv_path)
    required = {"case", "run", "VB_measured", "VB_estimated"}
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(
            "CSV is missing required column(s): " + ", ".join(sorted(missing))
        )

    data = data.copy()
    data["run"] = pd.to_numeric(data["run"], errors="coerce")
    data["VB_measured"] = pd.to_numeric(data["VB_measured"], errors="coerce")
    data["VB_estimated"] = pd.to_numeric(data["VB_estimated"], errors="coerce")
    data = data.dropna(subset=["case", "run", "VB_estimated"])
    data = data.sort_values(["case", "run"]).reset_index(drop=True)

    if data.empty:
        raise ValueError("The CSV has no usable rows.")
    return data


try:
    df = load_data(DATA_PATH)
except (FileNotFoundError, ValueError, pd.errors.ParserError) as exc:
    st.error(f"Unable to load demo data: {exc}")
    st.info(
        "Expected file: data/processed/demo_predictions.csv "
        "with columns case, run, VB_measured, VB_estimated."
    )
    st.stop()


# Sidebar controls. These values are illustrative placeholders, not validated
# engineering limits. Confirm them with the project guide before operational use.
st.sidebar.header("Demo controls")
case_values = sorted(df["case"].unique(), key=lambda value: str(value))
selected_case = st.sidebar.selectbox("Tool case", case_values)

watch_threshold = st.sidebar.slider(
    "Watch threshold (mm)",
    min_value=0.01,
    max_value=2.00,
    value=0.20,
    step=0.01,
)
replace_threshold = st.sidebar.slider(
    "Replace threshold (mm)",
    min_value=0.02,
    max_value=3.00,
    value=0.30,
    step=0.01,
)

st.sidebar.caption("Example thresholds, to be confirmed.")
if replace_threshold <= watch_threshold:
    st.sidebar.error("Replace threshold must be greater than Watch threshold.")
    st.stop()

case_df = df.loc[df["case"] == selected_case].sort_values("run").reset_index(drop=True)
run_options = case_df["run"].drop_duplicates().tolist()

if not run_options:
    st.warning("There are no runs available for this case.")
    st.stop()

selected_run = st.sidebar.select_slider(
    "Step through runs",
    options=run_options,
    value=run_options[-1],
    format_func=lambda value: str(int(value)) if float(value).is_integer() else str(value),
)

history = case_df.loc[case_df["run"] <= selected_run].copy()
current_rows = case_df.loc[case_df["run"] == selected_run]
current = current_rows.iloc[-1]

# Status is calculated from the model estimate for the selected run.
estimated_wear = float(current["VB_estimated"])
if estimated_wear >= replace_threshold:
    status = "Replace"
    status_color = "red"
elif estimated_wear >= watch_threshold:
    status = "Watch"
    status_color = "orange"
else:
    status = "OK"
    status_color = "green"

st.subheader(f"Tool case: {selected_case}")
st.caption(
    f"Showing {len(history)} of {len(case_df)} runs through run "
    f"{int(selected_run) if float(selected_run).is_integer() else selected_run}."
)

metric1, metric2, metric3 = st.columns(3)
metric1.metric("Estimated wear", f"{estimated_wear:.3f} mm")
measured_value = current["VB_measured"]
metric2.metric(
    "Measured wear",
    "Not available" if pd.isna(measured_value) else f"{float(measured_value):.3f} mm",
)
metric3.metric("Wear status", status)

if status == "Replace":
    st.error("Status: REPLACE — the estimated wear meets or exceeds the example Replace threshold.")
elif status == "Watch":
    st.warning("Status: WATCH — the estimated wear meets or exceeds the example Watch threshold.")
else:
    st.success("Status: OK — the estimated wear is below the example Watch threshold.")

st.markdown("### Wear progression")
chart_data = history.set_index("run")[["VB_estimated", "VB_measured"]].rename(
    columns={
        "VB_estimated": "Estimated wear",
        "VB_measured": "Measured wear",
    }
)
st.line_chart(chart_data, y=["Estimated wear", "Measured wear"], x_label="Run", y_label="Wear (mm)")

with st.expander("Show data through selected run"):
    display_df = history[["case", "run", "VB_measured", "VB_estimated"]].copy()
    st.dataframe(display_df, use_container_width=True, hide_index=True)

st.caption(
    "Status is based on VB_estimated and the adjustable example thresholds. "
    "Thresholds are placeholders for demonstration only; confirm them with the project guide."
)
