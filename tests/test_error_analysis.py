"""Tests for src/error_analysis.py (made-up data with known answers, plus real-data checks)."""
import unittest

import numpy as np
import pandas as pd

from src import error_analysis as ea
from src import paths


class TestSaturationFraction(unittest.TestCase):

    def test_half_at_ceiling(self):
        self.assertAlmostEqual(ea.saturation_fraction([10.0, 10.0, 5.0, 5.0]), 0.5)

    def test_none_at_ceiling(self):
        self.assertEqual(ea.saturation_fraction([1.0, 2.0, 3.0]), 0.0)

    def test_level_itself_counts(self):
        self.assertEqual(ea.saturation_fraction([ea.SATURATION_LEVEL]), 1.0)

    def test_empty_gives_nan(self):
        self.assertTrue(np.isnan(ea.saturation_fraction([])))


class TestErrorByWearLevel(unittest.TestCase):

    def test_bins_counts_bias_and_mae(self):
        df = pd.DataFrame({"VB": [0.1, 0.15, 0.5, 1.2],
                           "pred": [0.2, 0.05, 0.5, 0.7],
                           "sat": [0.0, 0.0, 0.5, 1.0]})
        out = ea.error_by_wear_level(df).set_index("wear_level")
        self.assertEqual(out.loc["<=0.2", "n_runs"], 2)
        self.assertAlmostEqual(out.loc["<=0.2", "bias"], 0.0)       # +0.1 and -0.1
        self.assertAlmostEqual(out.loc["<=0.2", "MAE"], 0.1)
        self.assertAlmostEqual(out.loc[">0.8", "bias"], -0.5)       # underprediction is negative
        self.assertAlmostEqual(out.loc[">0.8", "MAE"], 0.5)
        self.assertAlmostEqual(out.loc[">0.8", "mean_saturation"], 1.0)

    def test_empty_bins_are_left_out(self):
        df = pd.DataFrame({"VB": [0.1], "pred": [0.1], "sat": [0.0]})
        self.assertEqual(len(ea.error_by_wear_level(df)), 1)


class TestClipEffect(unittest.TestCase):

    def _oof(self):
        rows = []
        for m in ("ridge", "linear"):
            rows += [dict(scheme="case", feature_set="all_21", model=m, VB=0.0, pred=-0.2),
                     dict(scheme="case", feature_set="all_21", model=m, VB=0.5, pred=0.5)]
        rows.append(dict(scheme="condition", feature_set="all_21", model="ridge", VB=0.0, pred=-9.0))
        return pd.DataFrame(rows)

    def test_clipping_helps_and_counts_negatives(self):
        out = ea.clip_effect(self._oof()).set_index("model")
        self.assertAlmostEqual(out.loc["ridge", "MAE_before"], 0.1)
        self.assertAlmostEqual(out.loc["ridge", "MAE_after_clip"], 0.0)
        self.assertEqual(out.loc["ridge", "negative_predictions"], 1)

    def test_only_the_requested_scheme_is_used(self):
        out = ea.clip_effect(self._oof()).set_index("model")
        self.assertEqual(out.loc["ridge", "negative_predictions"], 1)   # not 2


class TestSaturationCorrelations(unittest.TestCase):

    def _table(self):
        vb = np.linspace(0.1, 1.0, 10)
        heavy = pd.DataFrame({"sat": 0.8, "VB": vb, "f": vb * 2})       # perfectly increasing
        light = pd.DataFrame({"sat": 0.0, "VB": vb, "f": -vb})          # perfectly decreasing
        return pd.concat([heavy, light], ignore_index=True)

    def test_correlations_have_expected_sign(self):
        corr, sizes = ea.saturation_correlations(self._table(), features=["f"])
        vals = corr.iloc[0, 1:].tolist()
        self.assertAlmostEqual(vals[0], 1.0)
        self.assertAlmostEqual(vals[1], -1.0)
        self.assertEqual(list(sizes.values()), [10, 10])

    def test_tiny_groups_give_nan(self):
        t = self._table().iloc[[0, 1, 10, 11]]
        corr, _ = ea.saturation_correlations(t, features=["f"])
        self.assertTrue(corr.iloc[0, 1:].isna().all())


_REAL_READY = (paths.PROCESSED_DIR / "features.csv").exists() and \
              (paths.PROCESSED_DIR / "oof_predictions.csv").exists() and paths.NASA_MAT.exists()


@unittest.skipUnless(_REAL_READY, "features / predictions not generated yet")
class TestRealData(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        from src.audit_data import load_mat_runs
        feats = pd.read_csv(paths.PROCESSED_DIR / "features.csv")
        cls.feats = feats[feats["usable"]].reset_index(drop=True)
        cls.df = ea.add_saturation(cls.feats, load_mat_runs(paths.NASA_MAT))

    def test_saturation_values_are_fractions(self):
        self.assertEqual(len(self.df), 146)
        self.assertTrue(self.df["sat"].between(0, 1).all())

    def test_forty_runs_have_at_least_five_percent_saturation(self):
        self.assertEqual(int((self.df["sat"] >= 0.05).sum()), 40)


if __name__ == "__main__":
    unittest.main()
