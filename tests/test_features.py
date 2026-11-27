"""Tests for src/features.py.

Most tests use made-up runs (idle stretch, then a cut with a known level), so
the expected answers can be worked out by hand. The last class checks the real
data and is skipped if the data files are not present.
"""
import unittest

import numpy as np

from src import features as ft
from src import paths
from src.audit_data import CHANNELS


def make_run(idle=300, cut=700, dc_idle=1.0, dc_cut=5.0, vb=0.2, **over):
    """Fake run: `idle` idle readings then `cut` cutting readings.

    Every channel is constant (idle value 1.0, cut value 5.0 for smcDC and 2.0
    for the others), so the expected means are obvious.
    """
    n = idle + cut
    signals = {}
    for c in CHANNELS:
        lo, hi = (dc_idle, dc_cut) if c == "smcDC" else (0.1, 2.0)
        s = np.full(n, hi, dtype=float)
        s[:idle] = lo
        signals[c] = s
    run = {"case": 1, "run": 1, "VB": vb, "time": 1.0,
           "DOC": 1.5, "feed": 0.5, "material": 1, "signals": signals}
    run.update(over)
    return run


class TestColumns(unittest.TestCase):

    def test_there_are_21_features(self):
        self.assertEqual(len(ft.FEATURE_COLUMNS), 21)
        self.assertEqual(len(set(ft.FEATURE_COLUMNS)), 21)

    def test_run_and_time_are_not_features(self):
        for banned in ("run", "time", "case", "VB", "has_VB", "sample_index"):
            self.assertNotIn(banned, ft.FEATURE_COLUMNS)

    def test_expected_sensor_feature_names(self):
        self.assertIn("smcDC_mean", ft.FEATURE_COLUMNS)
        self.assertIn("AE_table_p95", ft.FEATURE_COLUMNS)
        self.assertIn("vib_spindle_std", ft.FEATURE_COLUMNS)
        for p in ("DOC", "feed", "material"):
            self.assertIn(p, ft.FEATURE_COLUMNS)


class TestEngagementStart(unittest.TestCase):

    def test_finds_known_start(self):
        r = make_run(idle=300)
        ok = np.ones(1000, dtype=bool)
        self.assertEqual(ft.find_engagement_start(r["signals"]["smcDC"], ok), 300)

    def test_returns_minus_one_when_no_cut(self):
        dc = np.full(1000, 1.0)
        self.assertEqual(ft.find_engagement_start(dc, np.ones(1000, dtype=bool)), -1)

    def test_short_spike_is_not_a_cut(self):
        dc = np.full(1000, 1.0)
        dc[400:410] = 9.0                      # only 10 readings, needs 50
        self.assertEqual(ft.find_engagement_start(dc, np.ones(1000, dtype=bool)), -1)

    def test_works_when_idle_level_is_zero(self):
        r = make_run(idle=250, cut=750, dc_idle=0.0)
        ok = np.ones(1000, dtype=bool)
        self.assertEqual(ft.find_engagement_start(r["signals"]["smcDC"], ok), 250)

    def test_corrupted_readings_do_not_trigger_a_cut(self):
        dc = np.full(1000, 1.0)
        dc[100:200] = 1e20                     # huge but flagged as corrupt
        ok = dc < 20
        self.assertEqual(ft.find_engagement_start(dc, ok), -1)


class TestFeaturesForRun(unittest.TestCase):

    def test_idle_part_is_left_out(self):
        row = ft.features_for_run(make_run())
        self.assertAlmostEqual(row["smcDC_mean"], 5.0)      # not pulled down by idle 1.0
        self.assertAlmostEqual(row["AE_table_mean"], 2.0)
        self.assertAlmostEqual(row["smcDC_std"], 0.0)
        self.assertAlmostEqual(row["smcDC_p95"], 5.0)
        self.assertEqual(row["engagement_start"], 300)
        self.assertEqual(row["n_used"], 700)

    def test_machining_settings_are_copied(self):
        row = ft.features_for_run(make_run())
        self.assertEqual((row["DOC"], row["feed"], row["material"]), (1.5, 0.5, 1))

    def test_corrupted_readings_are_ignored_not_averaged_in(self):
        clean = make_run()
        dirty = make_run()
        dirty["signals"]["smcAC"][600:650] = 1e26          # 50 corrupt readings in the cut
        r_clean, r_dirty = ft.features_for_run(clean), ft.features_for_run(dirty)
        self.assertEqual(r_dirty["n_corrupt"], 50)
        self.assertEqual(r_dirty["n_used"], 650)           # 700 - 50
        self.assertAlmostEqual(r_dirty["smcAC_mean"], r_clean["smcAC_mean"])   # still finite and equal
        self.assertTrue(np.isfinite(r_dirty["smcAC_std"]))

    def test_corruption_in_one_channel_drops_that_reading_for_all_channels(self):
        run = make_run()
        run["signals"]["vib_table"][400] = 1e30
        self.assertEqual(ft.features_for_run(run)["n_used"], 699)

    def test_run_without_a_cut_gets_nan_features_and_is_not_usable(self):
        run = make_run(dc_cut=1.0)                          # DC never rises
        row = ft.features_for_run(run)
        self.assertFalse(row["engagement_found"])
        self.assertFalse(row["usable"])
        self.assertTrue(np.isnan(row["smcDC_mean"]))

    def test_unlabelled_run_is_not_usable(self):
        row = ft.features_for_run(make_run(vb=np.nan))
        self.assertFalse(row["has_VB"])
        self.assertFalse(row["usable"])

    def test_labelled_run_with_cut_is_usable(self):
        self.assertTrue(ft.features_for_run(make_run())["usable"])

    def test_table_and_single_run_function_agree(self):
        """Training (table) and inference (single run) must give identical numbers."""
        runs = [make_run(vb=0.1), make_run(vb=0.4, dc_cut=7.0)]
        table = ft.build_feature_table(runs)
        for i, r in enumerate(runs):
            single = ft.features_for_run(r)
            for col in ft.FEATURE_COLUMNS:
                self.assertEqual(table.loc[i, col], single[col])

    def test_table_has_expected_columns_in_order(self):
        table = ft.build_feature_table([make_run()])
        self.assertEqual(list(table.columns), ft.META_COLUMNS + ft.FEATURE_COLUMNS)


@unittest.skipUnless(paths.NASA_MAT.exists(), "mill.mat not present")
class TestRealData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from src.audit_data import load_mat_runs
        cls.table = ft.build_feature_table(load_mat_runs(paths.NASA_MAT))

    def test_shape(self):
        self.assertEqual(len(self.table), 167)
        self.assertEqual(self.table.shape[1], len(ft.META_COLUMNS) + 21)

    def test_146_usable_runs(self):
        self.assertEqual(int(self.table["usable"].sum()), 146)

    def test_only_case12_run1_has_no_cut_found(self):
        nf = self.table[~self.table["engagement_found"]]
        self.assertEqual(list(zip(nf["case"], nf["run"])), [(12, 1)])

    def test_usable_runs_have_finite_features(self):
        u = self.table[self.table["usable"]]
        self.assertTrue(np.isfinite(u[ft.FEATURE_COLUMNS].to_numpy(dtype=float)).all())

    def test_corrupt_run_features_are_sane(self):
        """Case 2 run 1 had values near 1e26; its features must be ordinary numbers."""
        row = self.table[(self.table["case"] == 2) & (self.table["run"] == 1)].iloc[0]
        self.assertEqual(row["n_corrupt"], 683)
        for col in ft.SENSOR_FEATURES:
            self.assertLess(abs(row[col]), 20, msg=col)

    def test_cut_start_is_in_a_plausible_range(self):
        found = self.table[self.table["engagement_found"]]
        self.assertGreaterEqual(found["engagement_start"].min(), 0)
        self.assertLess(found["engagement_start"].max(), 3000)


if __name__ == "__main__":
    unittest.main()
