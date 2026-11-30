"""Interactive (hover, zoom) Altair charts for the dashboard.

Altair is imported inside the functions, so importing this module never fails if it is
missing; the app then falls back to the static matplotlib figures in dashboard_logic.py.

The tests for this file build every chart and call .to_dict(), which checks the chart
against the Vega-Lite schema. They are skipped on a computer without Altair.
"""
import pandas as pd

from src.dashboard_logic import AGREEMENT_LABELS, with_labels

STATUS_DOMAIN = ["OK", "Watch", "Replace"]
STATUS_COLORS = ["#2e7d32", "#ef6c00", "#c62828"]
AGREEMENT_DOMAIN = list(AGREEMENT_LABELS) + ["No measurement"]
AGREEMENT_COLORS = ["#cfd8dc", "#ef6c00", "#c62828", "#ffffff"]

MODES = {
    "Status from the estimate": ("est_status", STATUS_DOMAIN, STATUS_COLORS, "Status (estimate)"),
    "Status from the measured wear": ("meas_status", STATUS_DOMAIN + ["No measurement"],
                                      STATUS_COLORS + ["#ffffff"], "Status (measured)"),
    "Where they disagree": ("agreement", AGREEMENT_DOMAIN, AGREEMENT_COLORS, "Estimate vs measurement"),
}


def fleet_heatmap(long_df, order, mode, max_run):
    """Tools as rows, run numbers as columns, coloured by status or by disagreement."""
    import altair as alt
    field, domain, colors, title = MODES[mode]
    return (
        alt.Chart(long_df)
        .mark_rect(stroke="white", strokeWidth=1)
        .encode(
            x=alt.X("run:O", title="Run number (blank = no measurement at that run)",
                    scale=alt.Scale(domain=list(range(1, int(max_run) + 1)))),
            y=alt.Y("label:N", title=None, sort=list(order)),
            color=alt.Color(f"{field}:N", title=title, scale=alt.Scale(domain=domain, range=colors)),
            tooltip=[
                alt.Tooltip("label:N", title="Tool"),
                alt.Tooltip("run:O", title="Run"),
                alt.Tooltip("estimate:Q", title="Estimated wear (mm)", format=".3f"),
                alt.Tooltip("measured:Q", title="Measured wear (mm)", format=".3f"),
                alt.Tooltip("est_status:N", title="Status from estimate"),
                alt.Tooltip("meas_status:N", title="Status from measurement"),
            ],
        )
        .properties(height=max(320, 26 * len(order)))
    )


def accuracy_scatter(df, watch, replace):
    """Estimated against measured wear for every run, with the limits drawn in."""
    import altair as alt
    d = with_labels(df)
    d = d[d["VB_measured"].notna()].copy()
    d["Material"] = d["Material"].replace("", "unknown")
    d["Error (mm)"] = d["VB_estimated"] - d["VB_measured"]
    lim = float(max(d["VB_measured"].max(), d["VB_estimated"].max())) * 1.05
    scale = alt.Scale(domain=[0, lim])
    points = (
        alt.Chart(d)
        .mark_circle(size=70, opacity=0.75)
        .encode(
            x=alt.X("VB_measured:Q", title="Measured wear (mm)", scale=scale),
            y=alt.Y("VB_estimated:Q", title="Estimated wear (mm)", scale=scale),
            color=alt.Color("Material:N", title="Material"),
            tooltip=[
                alt.Tooltip("Tool:N", title="Tool"),
                alt.Tooltip("run:Q", title="Run"),
                alt.Tooltip("VB_measured:Q", title="Measured (mm)", format=".3f"),
                alt.Tooltip("VB_estimated:Q", title="Estimated (mm)", format=".3f"),
                alt.Tooltip("Error (mm):Q", format="+.3f"),
            ],
        )
    )
    diagonal = (
        alt.Chart(pd.DataFrame({"x": [0, lim], "y": [0, lim]}))
        .mark_line(color="black", strokeDash=[5, 4])
        .encode(x="x:Q", y="y:Q")
    )
    layers = [points, diagonal]
    for level, color in ((watch, "#ef6c00"), (replace, "#c62828")):
        frame = pd.DataFrame({"v": [float(level)]})
        layers.append(alt.Chart(frame).mark_rule(color=color, strokeDash=[2, 3]).encode(y="v:Q"))
        layers.append(alt.Chart(frame).mark_rule(color=color, strokeDash=[2, 3]).encode(x="v:Q"))
    return alt.layer(*layers).properties(height=430).interactive()
