"""Tests for src/calibration.py (made-up data with known answers)."""
import unittest

import numpy as np
import pandas as pd

from src import calibration as cal
from src import paths
from src.audit_data import CHANNELS
from src.features import FEATURE_COLUMNS


def make_table(n_cases=5, runs=10, case_bias=None, seed=1):
    """Fake modelling table where VB is a clean linear function of smcDC_mean.

    case_bias: {case: amount added to that case's VB}, to imitate a case the base model
    systematically under-predicts.
    """
    rng = np.random.default_rng(seed)
    case_bias = case_bias or {}
    rows = []
    for case in range(1, n_cases + 1):
        for run in range(1, runs + 1):
            row = {c: rng.normal(size=1)[0] * 0.01 for c in FEATURE_COLUMNS}
            row["smcDC_mean"] = run * 0.1 + rng.normal(scale=0.005)
            row.update({"case": case, "run": run, "DOC": 1.5, "feed": 0.5, "material": 1})
            row["VB"] = 0.5 * row["smcDC_mean"] + 0.05 + case_bias.get(case, 0.0)
            rows.append(row)
    return pd.DataFrame(rows)


class TestShiftFeatures(unittest.TestCase):

    def _frame(self):
        d = {f"{c}_{s}": [1.0, 3.0] for c in CHANNELS for s in ("mean", "std", "p95")}
        return pd.DataFrame(d)

    def test_identity_shift_changes_nothing(self):
        X = self._frame()
        out = cal.shift_features(X, {c: 1.0 for c in CHANNELS}, {c: 0.0 for c in CHANNELS})
        pd.testing.assert_frame_equal(out, X)

    def test_gain_and_offset_rules(self):
        X = self._frame()
        out = cal.shift_features(X, {c: 2.0 for c in CHANNELS}, {c: 10.0 for c in CHANNELS})
        self.assertEqual(out["smcAC_mean"].tolist(), [12.0, 16.0])   # 2*x + 10
        self.assertEqual(out["smcAC_p95"].tolist(), [12.0, 16.0])    # 2*x + 10
        self.assertEqual(out["smcAC_std"].tolist(), [2.0, 6.0])      # 2*x, no offset

    def test_original_frame_is_not_modified(self):
        X = self._frame()
        before = X.copy()
        cal.shift_features(X, {c: 3.0 for c in CHANNELS}, {c: 1.0 for c in CHANNELS})
        pd.testing.assert_frame_equal(X, before)


class TestCalibrate(unittest.TestCase):

    def test_offset_adds_the_mean_error(self):
        out = cal.calibrate([1.0, 2.0], [2.0, 3.0], [5.0], "offset")
        self.assertAlmostEqual(out[0], 6.0)

    def test_linear_leaves_perfect_predictions_alone(self):
        out = cal.calibrate([0.2, 0.4, 0.6], [0.2, 0.4, 0.6], [0.1, 0.9], "linear")
        np.testing.assert_allclose(out, [0.1, 0.9], atol=1e-9)

    def test_linear_fixes_a_constant_offset(self):
        out = cal.calibrate([0.2, 0.4, 0.6], [0.3, 0.5, 0.7], [0.8], "linear")
        self.assertAlmostEqual(out[0], 0.9, places=1)

    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            cal.calibrate([1], [1], [1], "magic")


class TestEligibleCases(unittest.TestCase):

    def test_cases_with_too_few_runs_are_excluded(self):
        t = pd.concat([make_table(n_cases=2, runs=10),
                       make_table(n_cases=1, runs=3).assign(case=9)], ignore_index=True)
        self.assertEqual(cal.eligible_cases(t), [1, 2])


class TestEvaluate(unittest.TestCase):

    def test_calibration_removes_a_systematic_bias(self):
        t = make_table(n_cases=5, runs=10, case_bias={3: 0.3})
        res = cal.evaluate_calibration(t, "real", ks=(2,), modes=("offset",), n_draws=10)
        r3 = res[res["case"] == 3]
        self.assertGreater(r3["MAE_before"].mean(), 0.2)           # base model misses by about 0.3
        self.assertLess(r3["MAE_after"].mean(), 0.05)              # offset calibration fixes it

    def test_before_is_identical_across_modes_for_the_same_draw(self):
        """Paired design: both modes are judged on the same test runs."""
        t = make_table()
        res = cal.evaluate_calibration(t, "real", ks=(2,), n_draws=5)
        piv = res.pivot_table(index=["case", "draw"], columns="mode", values="MAE_before")
        np.testing.assert_allclose(piv["offset"], piv["linear"])

    def test_simulated_shift_hurts_the_uncalibrated_model(self):
        t = make_table(n_cases=5, runs=10)
        real = cal.evaluate_calibration(t, "real", ks=(2,), modes=("offset",), n_draws=20)
        shifted = cal.evaluate_calibration(t, "simulated_shift", ks=(2,), modes=("offset",), n_draws=20)
        self.assertGreater(shifted["MAE_before"].mean(), real["MAE_before"].mean())

    def test_results_are_reproducible_with_the_same_seed(self):
        t = make_table()
        a = cal.evaluate_calibration(t, "simulated_shift", ks=(2,), n_draws=3, seed=7)
        b = cal.evaluate_calibration(t, "simulated_shift", ks=(2,), n_draws=3, seed=7)
        pd.testing.assert_frame_equal(a, b)

    def test_unknown_scenario_raises(self):
        with self.assertRaises(ValueError):
            cal.evaluate_calibration(make_table(), "dream")

    def test_summary_counts_cases_once_each(self):
        t = make_table(n_cases=4, runs=10)
        res = cal.evaluate_calibration(t, "real", ks=(2,), modes=("offset",), n_draws=4)
        s = cal.summarise(res)
        self.assertEqual(int(s["n_cases"].iloc[0]), 4)
        self.assertTrue((s["cases_improved"] <= s["n_cases"]).all())


@unittest.skipUnless((paths.PROCESSED_DIR / "features.csv").exists(), "features.csv not generated yet")
class TestRealEligibility(unittest.TestCase):

    def test_eight_cases_have_at_least_eight_labelled_runs(self):
        from src.validation import load_modelling_table
        table, _ = load_modelling_table()
        self.assertEqual(cal.eligible_cases(table), [1, 2, 3, 9, 10, 11, 12, 13])


if __name__ == "__main__":
    unittest.main()
