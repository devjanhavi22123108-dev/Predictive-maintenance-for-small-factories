"""Tests for src/dashboard_charts.py.

The chart tests build each chart and call .to_dict(), which checks the chart against the
Vega-Lite schema. They are skipped if Altair is not installed.
"""
import importlib.util
import unittest

import numpy as np
import pandas as pd

from src import dashboard_charts as dc
from src import dashboard_logic as dl

HAS_ALTAIR = importlib.util.find_spec("altair") is not None


def make_df():
    rows = []
    for case, (doc, feed, mat) in {1: (1.5, 0.5, 1), 2: (0.75, 0.25, 2)}.items():
        for run, est in zip(range(1, 6), [0.10, 0.18, 0.25, 0.32, 0.50]):
            rows.append(dict(case=case, run=run, VB_measured=est + 0.02, VB_estimated=est,
                             DOC=doc, feed=feed, material=mat))
    return pd.DataFrame(rows)


class TestModuleWithoutAltair(unittest.TestCase):

    def test_module_imports_without_altair(self):
        self.assertIn("Where they disagree", dc.MODES)

    def test_every_mode_names_a_column_that_fleet_long_creates(self):
        long = dl.fleet_long(make_df(), 0.2, 0.3)
        for mode, (field, domain, colors, title) in dc.MODES.items():
            with self.subTest(mode=mode):
                self.assertIn(field, long.columns)
                self.assertEqual(len(domain), len(colors))
                self.assertTrue(set(long[field]) <= set(domain))


@unittest.skipUnless(HAS_ALTAIR, "altair not installed")
class TestCharts(unittest.TestCase):

    def test_fleet_heatmap_validates_in_every_mode(self):
        long = dl.fleet_long(make_df(), 0.2, 0.3)
        order = dl.fleet_order(long, True)
        for mode in dc.MODES:
            with self.subTest(mode=mode):
                spec = dc.fleet_heatmap(long, order, mode, 8).to_dict()
                self.assertIn("encoding", spec)

    def test_accuracy_scatter_validates_and_has_all_layers(self):
        spec = dc.accuracy_scatter(make_df(), 0.2, 0.3).to_dict()
        self.assertEqual(len(spec["layer"]), 6)          # points, diagonal, 2 limits x 2 directions

    def test_scatter_ignores_unmeasured_runs(self):
        df = make_df()
        df.loc[0, "VB_measured"] = np.nan
        dc.accuracy_scatter(df, 0.2, 0.3).to_dict()


if __name__ == "__main__":
    unittest.main()
