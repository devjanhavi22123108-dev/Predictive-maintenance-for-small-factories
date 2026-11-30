"""Tests for the action, alert, evidence and fleet-history logic in src/dashboard_logic.py."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import dashboard_logic as dl

DEMO_CSV = Path(__file__).resolve().parents[1] / "dashboard" / "demo_predictions.csv"
W, R, M = 0.20, 0.30, 0.10


def make_df():
    """Tool 1: estimates .10 .18 .25 .32 .50 (measured = estimate + .02). Tool 2: runs 3, 4 unmeasured."""
    rows = []
    for run, est in zip(range(1, 6), [0.10, 0.18, 0.25, 0.32, 0.50]):
        rows.append(dict(case=1, run=run, VB_measured=est + 0.02, VB_estimated=est,
                         DOC=1.5, feed=0.5, material=1))
    for run, est in [(3, 0.05), (4, 0.22)]:
        rows.append(dict(case=2, run=run, VB_measured=np.nan, VB_estimated=est,
                         DOC=0.75, feed=0.25, material=2))
    return pd.DataFrame(rows)


class TestActionFor(unittest.TestCase):

    def test_each_level(self):
        cases = [(0.10, "Keep running", False, 5), (0.25, "Plan a tool change", True, 3),
                 (0.32, "Replace now", True, 2), (0.50, "Replace now", False, 1),
                 (0.15, "Keep running", False, 5), (0.22, "Plan a tool change", True, 3)]
        for est, action, confirm, priority in cases:
            with self.subTest(estimate=est):
                a = dl.action_for(est, W, R, M)
                self.assertEqual((a["action"], a["confirm"], a["priority"]), (action, confirm, priority))

    def test_just_outside_the_margin_needs_no_confirmation(self):
        self.assertFalse(dl.action_for(0.41, W, R, M)["confirm"])
        self.assertTrue(dl.action_for(0.39, W, R, M)["confirm"])

    def test_zero_margin_never_asks_for_confirmation(self):
        self.assertFalse(dl.action_for(0.30, W, R, 0.0)["confirm"])

    def test_reason_mentions_the_numbers_and_the_confirmation(self):
        text = dl.action_for(0.32, W, R, M)["reason"]
        self.assertIn("0.32", text)
        self.assertIn("0.30", text)
        self.assertIn("confirm by measuring", text)

    def test_notes(self):
        self.assertIn("underestimate", dl.action_for(0.85, W, R, M)["reason"])
        self.assertNotIn("underestimate", dl.action_for(0.50, W, R, M)["reason"])
        self.assertIn("ceiling", dl.action_for(0.5, W, R, M, ceiling_share=0.5)["reason"])
        self.assertNotIn("ceiling", dl.action_for(0.5, W, R, M, ceiling_share=0.01)["reason"])
        self.assertIn("5 corrupted", dl.action_for(0.5, W, R, M, n_corrupt=5)["reason"])
        self.assertNotIn("corrupted", dl.action_for(0.5, W, R, M, n_corrupt=0)["reason"])

    def test_missing_quality_values_are_ignored(self):
        a = dl.action_for(0.5, W, R, M, ceiling_share=np.nan, n_corrupt=np.nan)
        self.assertNotIn("Note", a["reason"])

    def test_invalid_limits_raise(self):
        with self.assertRaises(ValueError):
            dl.action_for(0.2, 0.3, 0.3)

    def test_checklists(self):
        self.assertTrue(dl.checklist_for("Replace now", False)[0].startswith("Change"))
        self.assertTrue(dl.checklist_for("Replace now", True)[0].startswith("Measure"))
        self.assertEqual(len(dl.checklist_for("Keep running", False)), 2)
        self.assertTrue(any("Schedule" in s for s in dl.checklist_for("Plan a tool change", False)))


class TestActionTable(unittest.TestCase):

    def test_sorted_most_urgent_first_and_empty_tools_left_out(self):
        t = dl.action_table(make_df(), 5, W, R, M)
        self.assertEqual(t["Tool"].tolist(), [1, 2])               # priority 1, then 3
        self.assertEqual(t["Suggested action"].tolist(), ["Replace now", "Plan a tool change"])
        t2 = dl.action_table(make_df(), 2, W, R, M)
        self.assertEqual(t2["Tool"].tolist(), [1])                  # tool 2 has no run <= 2

    def test_trend_and_percentage_columns(self):
        t = dl.action_table(make_df(), 5, W, R, M).set_index("Tool")
        self.assertEqual(t.loc[1, "Trend"], [0.1, 0.18, 0.25, 0.32, 0.5])
        self.assertEqual(t.loc[1, "Wear vs Replace limit (%)"], round(100 * 0.5 / R))
        self.assertTrue(np.isnan(t.loc[2, "Measured wear (mm)"]))

    def test_nothing_started_gives_an_empty_table(self):
        self.assertTrue(dl.action_table(make_df(), 0, W, R, M).empty)

    def test_summary_sentence(self):
        df = make_df()
        text = dl.shift_summary(dl.action_table(df, 5, W, R, M), 2, 5)
        self.assertIn("1 of 2 tools", text)
        self.assertIn("1 should be measured", text.replace("1 should", "1 should"))
        text2 = dl.shift_summary(dl.action_table(df, 2, W, R, M), 2, 2)
        self.assertIn("1 tool(s) have no recorded run yet", text2)
        self.assertIn("no tool has a recorded run", dl.shift_summary(pd.DataFrame(), 2, 0))

    def test_quality_columns_flow_into_the_reason(self):
        df = make_df().assign(dc_ceiling_share=0.8, n_corrupt_ignored=3)
        t = dl.action_table(df, 5, W, R, M).set_index("Tool")
        self.assertIn("ceiling", t.loc[1, "Why"])
        self.assertIn("3 corrupted", t.loc[1, "Why"])


class TestAlertLog(unittest.TestCase):

    def test_events_and_order(self):
        log = dl.alert_log(make_df(), 5, W, R)
        self.assertEqual(list(zip(log["Run"], log["Tool"])), [(3, 1), (4, 1), (4, 2)])
        self.assertIn("Watch", log.loc[0, "Event"])
        self.assertIn("Replace", log.loc[1, "Event"])

    def test_only_events_up_to_the_replay_step(self):
        self.assertEqual(len(dl.alert_log(make_df(), 3, W, R)), 1)
        self.assertEqual(len(dl.alert_log(make_df(), 0, W, R)), 0)


class TestEvidence(unittest.TestCase):

    def _df(self):
        return pd.DataFrame({"case": 1, "run": [1, 2, 3, 4, 5],
                             "VB_estimated": [0.1, 0.25, 0.15, 0.5, 0.35],
                             "VB_measured": [0.1, 0.15, 0.35, 0.5, np.nan]})

    def test_status_agreement(self):
        a = dl.status_agreement(self._df(), W, R)
        self.assertEqual((a["n"], a["same"], a["early"], a["late"]), (4, 2, 1, 1))
        self.assertAlmostEqual(a["pct_same"], 50.0)

    def test_decision_evidence(self):
        df = pd.DataFrame({"case": 1, "run": [1, 2, 3, 4],
                           "VB_estimated": [0.5, 0.35, 0.15, 0.1], "VB_measured": [0.5, 0.25, 0.4, 0.1]})
        e = dl.decision_evidence(df, W, R, M)
        self.assertEqual((e["flagged_replace"], e["flagged_and_truly"], e["truly_replace"]), (2, 1, 2))
        self.assertEqual((e["false_alarms"], e["misses"], e["wrong_total"]), (1, 1, 2))
        self.assertEqual((e["wrong_within_margin"], e["runs_within_margin"]), (1, 1))
        self.assertAlmostEqual(e["precision_pct"], 50.0)
        self.assertAlmostEqual(e["recall_pct"], 50.0)
        self.assertAlmostEqual(e["margin_share_pct"], 25.0)
        self.assertAlmostEqual(e["wrong_covered_pct"], 50.0)

    def test_no_decisions_does_not_divide_by_zero(self):
        df = pd.DataFrame({"case": 1, "run": [1], "VB_estimated": [0.1], "VB_measured": [0.1]})
        e = dl.decision_evidence(df, W, R, M)
        self.assertTrue(np.isnan(e["precision_pct"]))
        self.assertTrue(np.isnan(e["recall_pct"]))
        self.assertTrue(np.isnan(e["wrong_covered_pct"]))

    def test_error_by_level(self):
        df = pd.DataFrame({"VB_measured": [0.1, 0.15, 0.9], "VB_estimated": [0.2, 0.05, 0.5]})
        out = dl.error_by_level(df).set_index("Wear level (mm)")
        self.assertEqual(out.loc["0.0-0.2", "Runs"], 2)
        self.assertAlmostEqual(out.loc["0.0-0.2", "Bias (mm)"], 0.0)
        self.assertAlmostEqual(out.loc["0.0-0.2", "Typical error (mm)"], 0.1)
        self.assertAlmostEqual(out.loc["0.8+", "Bias (mm)"], -0.4)
        self.assertEqual(list(out.index), sorted(out.index))      # labels sort in numeric order


class TestFleet(unittest.TestCase):

    def test_long_table(self):
        long = dl.fleet_long(make_df(), W, R)
        self.assertEqual(len(long), 7)
        t1 = long[long["Tool"] == 1]
        self.assertTrue((t1["label"] == "Tool 1 | cast iron | DOC 1.5 | feed 0.5").all())
        self.assertEqual(t1["est_status"].tolist(), ["OK", "OK", "Watch", "Replace", "Replace"])
        self.assertTrue((t1["agreement"] == "Same").all())
        t2 = long[long["Tool"] == 2]
        self.assertTrue((t2["meas_status"] == "No measurement").all())
        self.assertTrue((t2["agreement"] == "No measurement").all())

    def test_early_and_late_alerts_are_labelled(self):
        df = pd.DataFrame({"case": 1, "run": [1, 2], "VB_estimated": [0.35, 0.10],
                           "VB_measured": [0.10, 0.35]})
        long = dl.fleet_long(df, W, R)
        self.assertEqual(long["agreement"].tolist(),
                         ["Estimate earlier (early alert)", "Estimate later (late alert)"])

    def test_grouping_puts_replicate_tools_next_to_each_other(self):
        rows = []
        for case, (doc, feed, mat) in {1: (1.5, 0.5, 1), 2: (0.75, 0.25, 2), 3: (1.5, 0.5, 1)}.items():
            rows.append(dict(case=case, run=1, VB_measured=0.1, VB_estimated=0.1, DOC=doc, feed=feed, material=mat))
        long = dl.fleet_long(pd.DataFrame(rows), W, R)
        plain = [int(s.split()[1]) for s in dl.fleet_order(long, False)]
        grouped = [int(s.split()[1]) for s in dl.fleet_order(long, True)]
        self.assertEqual(plain, [1, 2, 3])
        self.assertEqual(grouped, [1, 3, 2])

    def test_works_without_optional_columns(self):
        df = make_df()[["case", "run", "VB_measured", "VB_estimated"]]
        long = dl.fleet_long(df, W, R)
        self.assertEqual(long["label"].iloc[0], "Tool 1")
        self.assertEqual(len(dl.fleet_order(long, True)), 2)


class TestFallbackFigures(unittest.TestCase):

    def _save(self, fig):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "f.png"
            fig.savefig(p)
            self.assertGreater(p.stat().st_size, 1000)

    def test_heatmap_in_every_mode(self):
        long = dl.fleet_long(make_df(), W, R)
        order = dl.fleet_order(long, True)
        for mode in ("Status from the estimate", "Status from the measured wear", "Where they disagree"):
            with self.subTest(mode=mode):
                self._save(dl.plot_fleet_heatmap(long, order, mode, 6))

    def test_scatter(self):
        self._save(dl.plot_accuracy_scatter(make_df(), W, R))


@unittest.skipUnless(DEMO_CSV.exists(), "demo_predictions.csv not present")
class TestRealData(unittest.TestCase):
    """Pins the numbers shown on the dashboard's accuracy page (example limits 0.20 / 0.30, margin 0.10)."""

    @classmethod
    def setUpClass(cls):
        cls.df = dl.load_demo_data(DEMO_CSV)

    def test_status_agreement(self):
        a = dl.status_agreement(self.df, W, R)
        self.assertEqual((a["n"], a["same"], a["early"], a["late"]), (146, 115, 21, 10))

    def test_decision_evidence(self):
        e = dl.decision_evidence(self.df, W, R, M)
        self.assertEqual((e["flagged_replace"], e["flagged_and_truly"], e["truly_replace"]), (78, 65, 70))
        self.assertEqual((e["false_alarms"], e["misses"], e["wrong_total"]), (13, 5, 18))
        self.assertEqual((e["wrong_within_margin"], e["runs_within_margin"]), (12, 43))

    def test_every_replay_step_gives_a_valid_table(self):
        for step in (1, 6, 23):
            with self.subTest(step=step):
                t = dl.action_table(self.df, step, W, R, M)
                self.assertTrue(t["Tool"].is_unique)
                self.assertTrue((t["_priority"].diff().dropna() >= 0).all())

    def test_quality_columns_are_present_if_the_file_was_built_with_raw_data(self):
        if "dc_ceiling_share" not in self.df.columns:
            self.skipTest("demo file has no quality columns")
        self.assertTrue(self.df["dc_ceiling_share"].between(0, 1).all())
        self.assertEqual(int(self.df["n_corrupt_ignored"].sum()), 683)


if __name__ == "__main__":
    unittest.main()
