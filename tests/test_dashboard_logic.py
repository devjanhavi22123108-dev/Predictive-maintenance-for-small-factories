"""Tests for src/dashboard_logic.py (made-up data with known answers, plus real-data checks)."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import dashboard_logic as dl
from src.audit_data import CHANNELS

DEMO_CSV = Path(__file__).resolve().parents[1] / "dashboard" / "demo_predictions.csv"


def make_df():
    """Two tools. Tool 1 wears 0.1 -> 0.5 over runs 1..5; tool 2 has runs 3, 4 only."""
    rows = []
    for run, est in zip(range(1, 6), [0.10, 0.18, 0.25, 0.32, 0.50]):
        rows.append(dict(case=1, run=run, VB_measured=est + 0.02, VB_estimated=est,
                         DOC=1.5, feed=0.5, material=1))
    for run, est in [(3, 0.05), (4, 0.22)]:
        rows.append(dict(case=2, run=run, VB_measured=np.nan, VB_estimated=est,
                         DOC=0.75, feed=0.25, material=2))
    return pd.DataFrame(rows)


class TestStatus(unittest.TestCase):

    def test_boundaries(self):
        self.assertEqual(dl.status_for(0.199, 0.2, 0.3), "OK")
        self.assertEqual(dl.status_for(0.2, 0.2, 0.3), "Watch")
        self.assertEqual(dl.status_for(0.299, 0.2, 0.3), "Watch")
        self.assertEqual(dl.status_for(0.3, 0.2, 0.3), "Replace")

    def test_replace_must_exceed_watch(self):
        with self.assertRaises(ValueError):
            dl.status_for(0.1, 0.3, 0.3)


class TestCrossings(unittest.TestCase):

    def test_first_crossing(self):
        d = make_df()
        d1 = d[d.case == 1]
        self.assertEqual(dl.first_crossing(d1, "VB_estimated", 0.3), 4)
        self.assertEqual(dl.first_crossing(d1, "VB_measured", 0.3), 4)       # measured 0.34 at run 4
        self.assertIsNone(dl.first_crossing(d1, "VB_estimated", 0.3, upto=3))

    def test_text_covers_all_cases(self):
        d1 = make_df().query("case == 1")
        self.assertIn("not reached yet", dl.crossing_text(d1, 2, 0.3, "Replace"))
        self.assertIn("the estimate reached it at run 4", dl.crossing_text(d1, 5, 0.3, "Replace"))
        only_meas = d1.assign(VB_estimated=0.0)
        self.assertIn("measured wear reached it", dl.crossing_text(only_meas, 5, 0.3, "Replace"))
        self.assertIn("has not reached it yet", dl.crossing_text(d1.assign(VB_measured=0.0), 5, 0.3, "Replace"))


class TestBoard(unittest.TestCase):

    def test_status_at_different_replay_steps(self):
        d = make_df()
        b = dl.tool_board(d, 2, 0.2, 0.3).set_index("Tool")
        self.assertEqual(b.loc[1, "Status"], "OK")                 # latest run <= 2 is run 2 (0.18)
        self.assertEqual(b.loc[2, "Status"], "No data yet")        # tool 2 has no run <= 2
        b = dl.tool_board(d, 5, 0.2, 0.3).set_index("Tool")
        self.assertEqual(b.loc[1, "Status"], "Replace")
        self.assertEqual(b.loc[2, "Status"], "Watch")              # latest run 4 -> 0.22
        self.assertEqual(b.loc[1, "Action"], "Change the tool now")

    def test_metadata_and_counts(self):
        b = dl.tool_board(make_df(), 5, 0.2, 0.3).set_index("Tool")
        self.assertEqual(b.loc[1, "Material"], "cast iron")
        self.assertEqual(b.loc[2, "Material"], "steel")
        self.assertEqual(b.loc[1, "Runs measured"], 5)
        self.assertTrue(np.isnan(b.loc[2, "Measured wear (mm)"]))
        self.assertEqual(dl.status_counts(dl.tool_board(make_df(), 5, 0.2, 0.3)),
                         {"OK": 0, "Watch": 1, "Replace": 1, "No data yet": 0})

    def test_works_without_optional_columns(self):
        d = make_df()[["case", "run", "VB_measured", "VB_estimated"]]
        self.assertEqual(len(dl.tool_board(d, 5, 0.2, 0.3)), 2)


class TestCalibrationPlayground(unittest.TestCase):

    def _biased(self):
        runs = list(range(1, 11))
        truth = np.linspace(0.05, 0.60, 10)
        return pd.DataFrame({"case": 1, "run": runs, "VB_measured": truth,
                             "VB_estimated": truth - 0.15})       # model underpredicts by 0.15

    def test_spread_and_earliest_runs(self):
        runs = list(range(1, 14))
        self.assertEqual(len(dl.spread_runs(runs, 3)), 3)
        self.assertEqual(dl.spread_runs(runs, 3), [3, 7, 11])
        self.assertEqual(dl.spread_runs(runs, 0), [])
        self.assertEqual(dl.spread_runs(runs, 99), runs)
        self.assertEqual(dl.earliest_runs(runs, 2), [1, 2])

    def test_no_calibration_runs_changes_nothing(self):
        out, m = dl.calibrate_case(self._biased(), [])
        pd.testing.assert_series_equal(out["VB_calibrated"], out["VB_estimated"], check_names=False)
        self.assertEqual(m["mae_before"], m["mae_after"])

    def test_calibration_removes_a_constant_bias(self):
        df = self._biased()
        out, m = dl.calibrate_case(df, dl.spread_runs(df["run"].tolist(), 3))
        self.assertAlmostEqual(m["mae_before"], 0.15, places=6)
        self.assertLess(m["mae_after"], 0.05)
        self.assertEqual(m["n_calibration"], 3)
        self.assertEqual(m["n_evaluation"], 7)

    def test_calibrated_estimates_never_negative(self):
        df = self._biased().assign(VB_measured=lambda d: d["VB_measured"] - 1.0)
        out, _ = dl.calibrate_case(df, [1, 2, 3])
        self.assertTrue((out["VB_calibrated"] >= 0).all())

    def test_all_runs_used_leaves_nothing_to_evaluate(self):
        df = self._biased()
        _, m = dl.calibrate_case(df, df["run"].tolist())
        self.assertEqual(m["n_evaluation"], 0)
        self.assertTrue(np.isnan(m["mae_before"]))


class TestLoading(unittest.TestCase):

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            dl.load_demo_data(Path("nope.csv"))

    def test_missing_column(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "d.csv"
            pd.DataFrame({"case": [1], "run": [1]}).to_csv(p, index=False)
            with self.assertRaises(ValueError):
                dl.load_demo_data(p)

    def test_valid_file_is_sorted_and_typed(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "d.csv"
            make_df().sample(frac=1, random_state=1).to_csv(p, index=False)
            d = dl.load_demo_data(p)
        self.assertEqual(list(zip(d["case"], d["run"]))[:2], [(1, 1), (1, 2)])
        self.assertTrue(pd.api.types.is_integer_dtype(d["case"]))


class TestFigures(unittest.TestCase):
    """Smoke tests: the figures build and can be written to a PNG."""

    def _save(self, fig):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "f.png"
            fig.savefig(p)
            self.assertGreater(p.stat().st_size, 1000)

    def test_tool_detail_at_start_and_end(self):
        d1 = make_df().query("case == 1")
        for upto in (1, 5):
            self._save(dl.plot_tool_detail(d1, upto, 0.2, 0.3))

    def test_tool_detail_with_a_single_run(self):
        self._save(dl.plot_tool_detail(make_df().query("case == 1").iloc[:1], 1, 0.2, 0.3))

    def test_calibration_figure(self):
        out, _ = dl.calibrate_case(make_df().query("case == 1"), [1, 3])
        self._save(dl.plot_calibration(out, [1, 3]))

    def test_signal_figure_with_corruption(self):
        n = 1000
        sig = {c: np.linspace(0, 1, n) for c in CHANNELS}
        sig["smcAC"][500:520] = 1e25
        from src.audit_data import corrupt_mask
        mask = corrupt_mask(sig)
        self._save(dl.plot_signals(sig, 300, mask, "test"))


@unittest.skipUnless(DEMO_CSV.exists(), "demo_predictions.csv not present")
class TestRealDemoData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = dl.load_demo_data(DEMO_CSV)

    def test_146_runs_16_tools(self):
        self.assertEqual(len(self.df), 146)
        self.assertEqual(self.df["case"].nunique(), 16)

    def test_board_has_one_row_per_tool(self):
        b = dl.tool_board(self.df, 99, dl.DEFAULT_WATCH, dl.DEFAULT_REPLACE)
        self.assertEqual(len(b), 16)
        self.assertEqual(sum(dl.status_counts(b).values()), 16)

    def test_a_well_behaved_tool_crosses_at_the_same_run(self):
        c10 = self.df[self.df["case"] == 10]
        self.assertEqual(dl.first_crossing(c10, "VB_estimated", 0.3),
                         dl.first_crossing(c10, "VB_measured", 0.3))

    def test_every_tool_figure_builds(self):
        for case, g in self.df.groupby("case"):
            with self.subTest(case=case):
                dl.plot_tool_detail(g, int(g["run"].max()), 0.2, 0.3)


if __name__ == "__main__":
    unittest.main()
