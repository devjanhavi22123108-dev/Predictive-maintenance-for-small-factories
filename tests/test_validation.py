"""Tests for src/validation.py and src/train_baselines.py.

Made-up tables with known answers, plus checks on the real features table that are
skipped if it has not been generated yet.
"""
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src import paths
from src import train_baselines as tb
from src import validation as val
from src.features import FEATURE_COLUMNS


def make_table(n_cases=6, runs_per_case=5, seed=0):
    """Fake modelling table: VB grows with run and with the feature smcDC_mean."""
    rng = np.random.default_rng(seed)
    rows = []
    for case in range(1, n_cases + 1):
        doc, feed, mat = [(1.5, 0.5, 1), (0.75, 0.5, 1), (1.5, 0.25, 2)][case % 3]
        for run in range(1, runs_per_case + 1):
            row = {c: rng.normal() for c in FEATURE_COLUMNS}
            row.update({"case": case, "run": run, "time": run * 2.0,
                        "DOC": doc, "feed": feed, "material": mat,
                        "smcDC_mean": run + rng.normal(scale=0.05)})
            row["VB"] = 0.1 * row["smcDC_mean"] + 0.01 * case
            rows.append(row)
    return pd.DataFrame(rows)


class TestGroups(unittest.TestCase):

    def test_case_groups(self):
        t = make_table()
        self.assertEqual(sorted(set(val.get_groups(t, "case"))), [1, 2, 3, 4, 5, 6])

    def test_condition_groups_are_labelled_by_settings(self):
        t = make_table()
        labels = set(val.get_groups(t, "condition"))
        self.assertIn("DOC1.5_feed0.5_mat1", labels)
        self.assertEqual(len(labels), 3)

    def test_unknown_scheme_raises(self):
        with self.assertRaises(ValueError):
            val.get_groups(make_table(), "random")


class TestLeaveOneGroupOut(unittest.TestCase):

    def test_every_run_is_predicted_exactly_once(self):
        t = make_table()
        pred = val.leave_one_group_out_predictions(
            LinearRegression(), t[["smcDC_mean"]], t["VB"], val.get_groups(t, "case"))
        self.assertEqual(len(pred), len(t))
        self.assertFalse(np.isnan(pred).any())

    def test_no_group_is_in_both_train_and_test(self):
        """Re-create the splits and check the property directly."""
        from sklearn.model_selection import LeaveOneGroupOut
        t = make_table()
        g = val.get_groups(t, "case")
        n_folds = 0
        for tr, te in LeaveOneGroupOut().split(t, groups=g):
            self.assertFalse(set(g[tr]) & set(g[te]))
            n_folds += 1
        self.assertEqual(n_folds, 6)

    def test_held_out_group_does_not_influence_its_own_prediction(self):
        """Corrupt ONE group's labels wildly: its own predictions must not change."""
        t = make_table()
        g = val.get_groups(t, "case")
        base = val.leave_one_group_out_predictions(LinearRegression(), t[["smcDC_mean"]], t["VB"], g)
        y2 = t["VB"].to_numpy().copy()
        y2[g == 3] += 1000.0
        changed = val.leave_one_group_out_predictions(LinearRegression(), t[["smcDC_mean"]], y2, g)
        np.testing.assert_allclose(changed[g == 3], base[g == 3])   # case 3 never saw its own labels
        self.assertFalse(np.allclose(changed[g != 3], base[g != 3]))  # the others did learn from it

    def test_learnable_signal_is_learned(self):
        t = make_table()
        pred = val.leave_one_group_out_predictions(
            LinearRegression(), t[["smcDC_mean"]], t["VB"], val.get_groups(t, "case"))
        self.assertLess(val.regression_metrics(t["VB"], pred)["MAE"], 0.05)


class TestMetrics(unittest.TestCase):

    def test_known_values(self):
        m = val.regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 4.0])
        self.assertAlmostEqual(m["MAE"], 1 / 3)
        self.assertAlmostEqual(m["RMSE"], np.sqrt(1 / 3))
        self.assertAlmostEqual(m["R2"], 1 - 1 / 2)

    def test_perfect_prediction(self):
        m = val.regression_metrics([1, 2, 3], [1, 2, 3])
        self.assertEqual((m["MAE"], m["RMSE"], m["R2"]), (0.0, 0.0, 1.0))

    def test_per_group_mae(self):
        t = pd.DataFrame({"case": [1, 1, 2], "run": [1, 2, 1], "VB": [1.0, 2.0, 3.0],
                          "DOC": 1.5, "feed": 0.5, "material": 1})
        out = val.per_group_mae(t, [1.5, 2.5, 3.0], "case").set_index("group")
        self.assertAlmostEqual(out.loc[1, "MAE"], 0.5)
        self.assertAlmostEqual(out.loc[2, "MAE"], 0.0)
        self.assertEqual(out.loc[1, "n_runs"], 2)


class TestLoading(unittest.TestCase):

    def test_missing_file_gives_helpful_error(self):
        with self.assertRaises(FileNotFoundError):
            val.load_modelling_table(paths.PROCESSED_DIR / "does_not_exist.csv")


class TestBaselineSetup(unittest.TestCase):

    def test_run_and_time_not_in_any_feature_set(self):
        for name, cols in tb.FEATURE_SETS.items():
            self.assertNotIn("run", cols, msg=name)
            self.assertNotIn("time", cols, msg=name)
            self.assertNotIn("case", cols, msg=name)
            self.assertNotIn("VB", cols, msg=name)

    def test_feature_sets_are_subsets_of_the_21(self):
        for name, cols in tb.FEATURE_SETS.items():
            self.assertTrue(set(cols) <= set(FEATURE_COLUMNS), msg=name)

    def test_feature_set_sizes(self):
        sizes = {k: len(v) for k, v in tb.FEATURE_SETS.items()}
        self.assertEqual(sizes, {"all_21": 21, "sensors_18": 18, "current_6": 6,
                                 "current_plus_settings_9": 9})

    def test_models_are_fresh_each_call(self):
        self.assertIsNot(tb.make_models()["ridge"], tb.make_models()["ridge"])

    def test_scaling_happens_inside_the_linear_pipelines(self):
        self.assertEqual(list(tb.make_models()["linear"].named_steps)[0], "standardscaler")

    def test_experiments_run_and_mean_baseline_is_beaten_on_learnable_data(self):
        t = make_table(n_cases=6, runs_per_case=6)
        results, oof = tb.run_experiments(t)
        self.assertEqual(set(results["scheme"]), {"case", "condition"})
        r = results[results["scheme"] == "case"].set_index(["model", "feature_set"])
        mean_mae = r.loc[("mean_baseline", "none"), "MAE"]
        lin_mae = r.loc[("linear", "all_21"), "MAE"]
        self.assertLess(lin_mae, mean_mae)
        # one prediction per run per (scheme, feature set, model)
        counts = oof.groupby(["scheme", "feature_set", "model"]).size()
        self.assertTrue((counts == len(t)).all())

    def test_output_paths_cannot_be_inside_raw(self):
        with self.assertRaises(PermissionError):
            paths.safe_output_path(paths.RAW_DIR / "oof_predictions.csv")


@unittest.skipUnless((paths.PROCESSED_DIR / "features.csv").exists(), "features.csv not generated yet")
class TestRealTable(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.table, cls.n_dropped = val.load_modelling_table()

    def test_146_usable_runs_and_21_dropped(self):
        self.assertEqual(len(self.table), 146)
        self.assertEqual(self.n_dropped, 21)

    def test_16_cases_and_8_conditions(self):
        self.assertEqual(self.table["case"].nunique(), 16)
        self.assertEqual(len(set(val.get_groups(self.table, "condition"))), 8)

    def test_each_condition_contains_exactly_two_cases(self):
        t = self.table.assign(cond=val.condition_label(self.table))
        self.assertTrue((t.groupby("cond")["case"].nunique() == 2).all())


if __name__ == "__main__":
    unittest.main()
