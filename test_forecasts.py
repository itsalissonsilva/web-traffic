"""Regression checks for forecast cutoffs, baselines and the published test panel."""
import csv
from datetime import date, timedelta
import json
import unittest

import numpy as np

from autoresearch import read_forecasts
from fetch import PAGES, RESULTS
from models import BLOCK, HORIZON, baselines, design, errors, metrics
from run import data


class ForecastTests(unittest.TestCase):
    def test_weekday_median_resists_a_single_spike(self):
        history = np.tile(np.arange(7)[:, None], (4, 1))
        history[-1] = 1000
        forecasts = baselines(history)
        self.assertEqual(forecasts["Last day"][0, 0], 1000)
        self.assertEqual(forecasts["Last week"][13, 0], 1000)
        np.testing.assert_array_equal(forecasts["Weekday median"][:, 0], np.arange(14) % 7)

    def test_smape_includes_zero_pairs(self):
        actual = np.array([0.0, 0.0, 3.0, 3.0])
        predicted = np.array([0.0, 4.0, 0.0, 1.0])
        np.testing.assert_allclose(errors(actual, predicted), [0, 200, 200, 100])

    def test_future_observations_cannot_change_features(self):
        first = 400
        days = [date(2023, 1, 1) + timedelta(days=i) for i in range(first + HORIZON)]
        values = np.arange(len(days) * 2, dtype=float).reshape(-1, 2)
        before = design(values, days, [first])
        values[first:] += 1_000_000
        after = design(values, days, [first])
        np.testing.assert_array_equal(before[0], after[0])
        np.testing.assert_array_equal(before[1], after[1])
        np.testing.assert_array_equal(after[2] - before[2], 1_000_000)


class RecordedForecasts(unittest.TestCase):
    def test_foundation_models(self):
        report = json.loads((RESULTS / "foundation.json").read_text(encoding="utf-8"))
        for stage, period in [("validation", "history"), ("test", "test")]:
            dates, counts = data(period)
            actual = counts[-BLOCK:]
            with (RESULTS / f"foundation-{stage}-predictions.csv").open(encoding="utf-8") as src:
                rows = list(csv.DictReader(src))
            self.assertEqual([(r["date"], r["article"]) for r in rows],
                             [(d.isoformat(), page) for d in dates[-BLOCK:] for page in PAGES])
            np.testing.assert_array_equal([int(r["actual"]) for r in rows], actual.ravel())
            for name in ("Chronos-2", "TimesFM 2.5"):
                with self.subTest(stage=stage, model=name):
                    low, median, high = [
                        np.array([float(r[f"{name} {q}"]) for r in rows]).reshape(actual.shape)
                        for q in ("p10", "p50", "p90")
                    ]
                    self.assertTrue(np.all((0 <= low) & (low <= median) & (median <= high)))
                    saved = report[stage][name]
                    for key, value in metrics(actual, median).items():
                        np.testing.assert_allclose(value, saved[key])
                    coverage = np.mean((low <= actual) & (actual <= high))
                    self.assertAlmostEqual(coverage, saved["coverage_80"])
                    self.assertAlmostEqual(np.mean(high - low), saved["mean_width_80"])

    def test_final_forecast(self):
        _, counts = data("test")
        panel = read_forecasts("test")
        np.testing.assert_array_equal(panel["actual"], counts)
        with (RESULTS / "final.csv").open(encoding="utf-8") as src:
            rows = list(csv.DictReader(src))
        self.assertEqual(len(rows), BLOCK * len(PAGES))
        forecast = np.array([float(r["prediction"]) for r in rows]).reshape(counts.shape)
        saved = json.loads((RESULTS / "confirmation.json").read_text(encoding="utf-8"))
        for key, actual in metrics(counts, forecast).items():
            # The CSV rounds estimates to four decimal places.
            np.testing.assert_allclose(actual, saved["scores"]["Autoresearch"][key], atol=1e-4)


if __name__ == "__main__":
    unittest.main()
