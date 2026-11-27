"""Tests for src/audit_data.py.

Most tests use tiny made-up runs so they work without the real data.
The last class checks the real files and is skipped if they are not present.
"""
import unittest

import numpy as np
import pandas as pd

from src import audit_data as ad
from src import paths


def make_run(case=1, run=1, vb=0.1, n=10, **overrides):
    """A small fake run with well-behaved signals."""
    signals = {c: np.linspace(-1.0, 1.0, n) for c in ad.CHANNELS}
    r = {"case": case, "run": run, "VB": vb, "time": float(run), "DOC": 1.5,
         "feed": 0.5, "material": 1, "signals": signals}
    r.update(overrides)
    return r


class TestCorruptMask(unittest.TestCase):

    def test_normal_signals_are_not_flagged(self):
        self.assertFalse(ad.corrupt_mask(make_run()["signals"]).any())

    def test_huge_value_is_flagged_in_any_channel(self):
        r = make_run()
        r["signals"]["AE_spindle"][3] = 1e26
        mask = ad.corrupt_mask(r["signals"])
        self.assertEqual(np.flatnonzero(mask).tolist(), [3])

    def test_nan_and_inf_are_flagged(self):
        r = make_run()
        r["signals"]["smcAC"][1] = np.nan
        r["signals"]["smcDC"][2] = np.inf
        self.assertEqual(np.flatnonzero(ad.corrupt_mask(r["signals"])).tolist(), [1, 2])

    def test_value_just_under_the_limit_is_kept(self):
        r = make_run()
        r["signals"]["vib_table"][0] = ad.ABS_LIMIT - 0.01
        self.assertFalse(ad.corrupt_mask(r["signals"]).any())

    def test_mismatched_channel_lengths_raise(self):
        r = make_run()
        r["signals"]["smcAC"] = np.zeros(5)
        with self.assertRaises(ValueError):
            ad.corrupt_mask(r["signals"])


class TestRunTable(unittest.TestCase):

    def test_counts_and_flags(self):
        good = make_run(case=1, run=1, vb=0.1)
        no_vb = make_run(case=1, run=2, vb=np.nan)
        bad = make_run(case=2, run=1, vb=0.2)
        bad["signals"]["smcAC"][4:7] = 1e20
        t = ad.build_run_table([good, no_vb, bad])
        self.assertEqual(len(t), 3)
        self.assertEqual(t["has_VB"].tolist(), [True, False, True])
        self.assertEqual(t["n_corrupt"].tolist(), [0, 0, 3])
        self.assertEqual(t.loc[2, "corrupt_first_idx"], 4)
        self.assertEqual(t.loc[2, "corrupt_last_idx"], 6)
        self.assertEqual(t.loc[0, "corrupt_first_idx"], -1)

    def test_run_number_gaps(self):
        runs = [make_run(case=3, run=n) for n in (1, 2, 4, 7)]
        gaps = ad.run_number_gaps(ad.build_run_table(runs))
        self.assertEqual(gaps, {3: [3, 5, 6]})

    def test_no_gaps_when_numbers_are_continuous(self):
        runs = [make_run(case=1, run=n) for n in (1, 2, 3)]
        self.assertEqual(ad.run_number_gaps(ad.build_run_table(runs)), {})

    def test_vb_decrease_detected_and_unlabelled_runs_ignored(self):
        runs = [make_run(run=1, vb=0.30), make_run(run=2, vb=np.nan),
                make_run(run=3, vb=0.25), make_run(run=4, vb=0.40)]
        decs = ad.vb_decreases(ad.build_run_table(runs))
        self.assertEqual(decs, [(1, 1, 0.30, 3, 0.25)])

    def test_legit_range_excludes_corrupt_values(self):
        r = make_run()
        r["signals"]["smcAC"][0] = 1e30
        lo, hi = ad.legit_range([r])["smcAC"]
        self.assertLessEqual(hi, 1.0)
        self.assertGreaterEqual(lo, -1.0)


class TestCompareCsv(unittest.TestCase):

    def _frame_from_runs(self, runs):
        parts = []
        for r in runs:
            n = len(r["signals"]["smcAC"])
            d = {"case": r["case"], "run": r["run"], "sample_index": np.arange(n), "VB": r["VB"]}
            d.update({c: r["signals"][c] for c in ad.CHANNELS})
            parts.append(pd.DataFrame(d))
        return pd.concat(parts, ignore_index=True)

    def test_identical_frame_has_no_problems(self):
        runs = [make_run(run=1, vb=0.1), make_run(run=2, vb=np.nan)]
        self.assertEqual(ad.compare_csv_to_runs(self._frame_from_runs(runs), runs), [])

    def test_changed_value_is_detected(self):
        runs = [make_run(run=1), make_run(run=2)]
        df = self._frame_from_runs(runs)
        df.loc[5, "vib_spindle"] += 0.001
        problems = ad.compare_csv_to_runs(df, runs)
        self.assertEqual(len(problems), 1)
        self.assertIn("vib_spindle", problems[0])

    def test_missing_rows_are_detected(self):
        runs = [make_run(run=1)]
        df = self._frame_from_runs(runs).iloc[:-1]
        self.assertIn("row count differs", ad.compare_csv_to_runs(df, runs)[0])

    def test_changed_vb_is_detected(self):
        runs = [make_run(run=1, vb=0.1)]
        df = self._frame_from_runs(runs)
        df["VB"] = 0.2
        self.assertTrue(any("VB" in p for p in ad.compare_csv_to_runs(df, runs)))


class TestReport(unittest.TestCase):

    def test_report_mentions_key_facts(self):
        bad = make_run(case=2, run=1)
        bad["signals"]["smcAC"][2] = 1e22
        runs = [make_run(case=1, run=1), bad]
        table = ad.build_run_table(runs)
        text = ad.format_report(table, [], ad.legit_range(runs))
        self.assertIn("Runs: **2**", text)
        self.assertIn("identical", text)
        self.assertIn("Corrupted sensor readings", text)

    def test_report_lists_csv_problems(self):
        runs = [make_run()]
        text = ad.format_report(ad.build_run_table(runs), ["column X differs"], ad.legit_range(runs))
        self.assertIn("column X differs", text)


@unittest.skipUnless(paths.NASA_MAT.exists(), "mill.mat not present")
class TestRealOriginalFile(unittest.TestCase):
    """Facts established by the audit, checked against the real mill.mat."""

    @classmethod
    def setUpClass(cls):
        cls.runs = ad.load_mat_runs(paths.NASA_MAT)
        cls.table = ad.build_run_table(cls.runs)

    def test_counts(self):
        self.assertEqual(len(self.table), 167)
        self.assertEqual(int(self.table["has_VB"].sum()), 146)
        self.assertEqual(self.table["case"].nunique(), 16)
        self.assertEqual(int(self.table["n_samples"].sum()), 1509360)

    def test_exactly_two_runs_have_corrupted_readings(self):
        bad = self.table[self.table["n_corrupt"] > 0]
        self.assertEqual(sorted(zip(bad["case"], bad["run"])), [(2, 1), (12, 1)])

    def test_odd_length_run_is_case12_run1(self):
        odd = self.table[self.table["n_samples"] != 9000]
        self.assertEqual(list(zip(odd["case"], odd["run"], odd["n_samples"])), [(12, 1, 15360)])


@unittest.skipUnless(paths.NASA_MAT.exists() and paths.CLEAN_CSV.exists(), "raw data not present")
class TestRealCsvMatchesOriginal(unittest.TestCase):

    def test_csv_identical_to_original(self):
        runs = ad.load_mat_runs(paths.NASA_MAT)
        df = pd.read_csv(paths.CLEAN_CSV, float_precision="round_trip")
        self.assertEqual(ad.compare_csv_to_runs(df, runs), [])


if __name__ == "__main__":
    unittest.main()
