"""Tests for src/final_model.py and src/demo_data.py."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src import demo_data as dd
from src import final_model as fm
from src import paths
from src.audit_data import CHANNELS
from src.features import FEATURE_COLUMNS, build_feature_table


def make_run(case=1, run=1, level=5.0, vb=0.2, idle=300, cut=700):
    """Fake raw run: idle stretch, then a cut whose DC level is `level`."""
    n = idle + cut
    signals = {}
    for c in CHANNELS:
        s = np.full(n, 2.0)
        if c == "smcDC":
            s[:idle] = 1.0
            s[idle:] = level
        signals[c] = s
    return {"case": case, "run": run, "VB": vb, "time": float(run), "DOC": 1.5,
            "feed": 0.5, "material": 1, "signals": signals}


def make_training_table():
    runs = [make_run(case=1 + i % 3, run=i, level=2.0 + 0.5 * i, vb=0.05 * i) for i in range(1, 13)]
    return build_feature_table(runs)


class TestBundle(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.table = make_training_table()
        cls.bundle = fm.train_final_model(cls.table)

    def test_bundle_contents(self):
        self.assertEqual(self.bundle["feature_columns"], FEATURE_COLUMNS)
        self.assertEqual(self.bundle["n_training_runs"], 12)
        self.assertEqual(self.bundle["clip_min"], 0.0)

    def test_predictions_are_never_negative(self):
        X = self.table.copy()
        X["smcDC_mean"] = -1000.0                      # extreme input pushes the line below zero
        self.assertTrue((fm.predict_from_features(self.bundle, X) >= 0).all())

    def test_column_order_does_not_matter(self):
        shuffled = self.table[FEATURE_COLUMNS[::-1]]
        np.testing.assert_allclose(fm.predict_from_features(self.bundle, shuffled),
                                   fm.predict_from_features(self.bundle, self.table))

    def test_missing_column_raises(self):
        with self.assertRaises(KeyError):
            fm.predict_from_features(self.bundle, self.table.drop(columns=["smcDC_mean"]))

    def test_missing_values_raise(self):
        X = self.table.copy()
        X.loc[0, "smcAC_std"] = np.nan
        with self.assertRaises(ValueError):
            fm.predict_from_features(self.bundle, X)

    def test_training_with_missing_features_raises(self):
        bad = self.table.copy()
        bad.loc[0, "smcAC_std"] = np.nan
        with self.assertRaises(ValueError):
            fm.train_final_model(bad)

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = fm.save_bundle(self.bundle, Path(tmp) / "m.joblib")
            loaded = fm.load_bundle(out)
        np.testing.assert_allclose(fm.predict_from_features(loaded, self.table),
                                   fm.predict_from_features(self.bundle, self.table))

    def test_saving_inside_raw_is_refused(self):
        with self.assertRaises(PermissionError):
            fm.save_bundle(self.bundle, paths.RAW_DIR / "model.joblib")

    def test_loading_missing_file_gives_helpful_error(self):
        with self.assertRaises(FileNotFoundError):
            fm.load_bundle(Path("does_not_exist.joblib"))


class TestPredictFromRun(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.table = make_training_table()
        cls.bundle = fm.train_final_model(cls.table)

    def test_single_run_matches_table_prediction(self):
        """Training-time and prediction-time feature code must agree."""
        run = make_run(case=2, run=7, level=5.5)
        single = fm.predict_vb_for_run(self.bundle, run)["VB_estimate"]
        row = build_feature_table([run])
        self.assertAlmostEqual(single, float(fm.predict_from_features(self.bundle, row)[0]))

    def test_corrupted_readings_are_reported_and_ignored(self):
        run = make_run()
        run["signals"]["AE_table"][500:520] = 1e25
        out = fm.predict_vb_for_run(self.bundle, run)
        self.assertEqual(out["n_corrupt_ignored"], 20)
        self.assertTrue(np.isfinite(out["VB_estimate"]))

    def test_run_without_a_cut_raises_instead_of_guessing(self):
        run = make_run(level=1.0)                       # DC never rises
        with self.assertRaises(ValueError):
            fm.predict_vb_for_run(self.bundle, run)


class TestDemoData(unittest.TestCase):

    def _inputs(self):
        table = pd.DataFrame({"case": [1, 1, 2], "run": [1, 2, 1], "time": [1.0, 2.0, 1.0],
                              "VB": [0.1, 0.3, 0.2], "DOC": 1.5, "feed": 0.5, "material": 1})
        oof = pd.DataFrame({"scheme": "case", "model": "ridge", "feature_set": "all_21",
                            "case": [1, 1, 2], "run": [1, 2, 1], "VB": [0.1, 0.3, 0.2],
                            "pred": [-0.05, 0.35, 0.25]})
        other = oof.assign(model="linear", pred=9.9)    # rows that must be ignored
        return table, pd.concat([oof, other], ignore_index=True)

    def test_columns_values_and_clipping(self):
        table, oof = self._inputs()
        out = dd.build_demo_table(oof, table)
        self.assertEqual(list(out.columns), dd.OUTPUT_COLUMNS)
        self.assertEqual(out["VB_estimated"].tolist(), [0.0, 0.35, 0.25])   # -0.05 clipped to 0
        self.assertEqual(out["VB_measured"].tolist(), [0.1, 0.3, 0.2])

    def test_sorted_by_case_then_run(self):
        table, oof = self._inputs()
        out = dd.build_demo_table(oof.sample(frac=1, random_state=0), table.iloc[::-1])
        self.assertEqual(list(zip(out["case"], out["run"])), [(1, 1), (1, 2), (2, 1)])

    def test_mismatch_raises(self):
        table, oof = self._inputs()
        with self.assertRaises(AssertionError):
            dd.build_demo_table(oof.iloc[1:], table)        # drops the first ridge row

    def test_quality_columns_are_added_when_given(self):
        table, oof = self._inputs()
        quality = pd.DataFrame({"case": [1, 1, 2], "run": [1, 2, 1],
                                "dc_ceiling_share": [0.0, 0.5, 0.9], "n_corrupt_ignored": [0, 0, 5]})
        out = dd.build_demo_table(oof, table, quality=quality)
        self.assertEqual(list(out.columns), dd.BASE_COLUMNS + dd.QUALITY_COLUMNS)
        self.assertEqual(out["n_corrupt_ignored"].tolist(), [0, 0, 5])
        self.assertEqual(out["dc_ceiling_share"].tolist(), [0.0, 0.5, 0.9])

    def test_output_is_not_allowed_inside_raw(self):
        with self.assertRaises(PermissionError):
            paths.safe_output_path(paths.RAW_DIR / "demo_predictions.csv")


_READY = (paths.PROCESSED_DIR / "features.csv").exists() and paths.NASA_MAT.exists()


@unittest.skipUnless(_READY, "features / raw data not available")
class TestRealData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from src.audit_data import load_mat_runs
        from src.validation import load_modelling_table
        cls.table, _ = load_modelling_table()
        cls.bundle = fm.train_final_model(cls.table)
        cls.runs = load_mat_runs(paths.NASA_MAT)

    def test_trained_on_146_runs(self):
        self.assertEqual(self.bundle["n_training_runs"], 146)

    def test_prediction_from_raw_run_matches_the_table_prediction(self):
        """For real runs, the raw-run route and the table route give the same number."""
        by_key = {(r["case"], r["run"]): r for r in self.runs}
        for key in [(1, 1), (13, 15), (2, 1)]:          # includes the corrupted run
            with self.subTest(run=key):
                row = self.table[(self.table["case"] == key[0]) & (self.table["run"] == key[1])]
                from_table = float(fm.predict_from_features(self.bundle, row)[0])
                from_raw = fm.predict_vb_for_run(self.bundle, by_key[key])["VB_estimate"]
                self.assertAlmostEqual(from_raw, from_table, places=9)

    def test_corrupted_run_gets_a_sane_estimate(self):
        by_key = {(r["case"], r["run"]): r for r in self.runs}
        est = fm.predict_vb_for_run(self.bundle, by_key[(2, 1)])
        self.assertEqual(est["n_corrupt_ignored"], 683)
        self.assertTrue(0 <= est["VB_estimate"] < 3)

    def test_unlabelled_odd_run_is_refused(self):
        by_key = {(r["case"], r["run"]): r for r in self.runs}
        with self.assertRaises(ValueError):
            fm.predict_vb_for_run(self.bundle, by_key[(12, 1)])


if __name__ == "__main__":
    unittest.main()
