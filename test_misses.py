"""Regression tests for the offline error comparison."""
from datetime import date, timedelta
import unittest

import numpy as np

from fetch import PAGES
from horizons import load_test_forecasts
from misses import BASELINE, largest_misses
from models import HORIZON
from run import data


class LargestMisses(unittest.TestCase):
    def test_rank_by_model_error_and_keep_the_same_baseline_rows(self):
        dates = [date(2026, 1, 1) + timedelta(days=i) for i in range(HORIZON + 1)]
        actual = np.full((len(dates), 2), 10, dtype=np.uint32)
        forecast, weekday = actual.copy(), actual.copy()
        forecast[0, 1] = 2
        forecast[-2, 1] = 18
        forecast[-1, 0] = 0
        weekday[0, 0] = 1000
        weekday[0, 1] = 11
        weekday[-2, 1] = 13
        weekday[-1, 0] = 4
        rows = largest_misses(dates, ["A", "B"], actual, forecast, weekday, 3)
        self.assertEqual([(r["date"], r["article"], r["lead"]) for r in rows],
                         [(dates[-1], "A", 1), (dates[0], "B", 1), (dates[-2], "B", HORIZON)])
        self.assertEqual([r["error"] for r in rows], [10, 8, 8])
        self.assertEqual([r["weekday_error"] for r in rows], [6, 1, 3])

    def test_reject_bad_panels_and_counts(self):
        actual = np.zeros((1, 2))
        for panel, top in [(actual, 0), (actual, 3), (actual[:, :1], 1), ([[0, np.nan]], 1)]:
            with self.subTest(top=top, panel=panel), self.assertRaises(ValueError):
                largest_misses([date(2026, 1, 1)], ["A", "B"], actual, panel, actual, top)

    def test_saved_errors_and_weekdays_at_the_forecast_cutoff(self):
        dates, actual, forecasts = load_test_forecasts()
        rows = largest_misses(dates, PAGES, actual, forecasts["TimesFM 2.5"], forecasts[BASELINE], 5)
        self.assertEqual((rows[0]["date"], rows[0]["article"], rows[0]["lead"]),
                         (date(2026, 6, 17), "Argentina", 14))
        self.assertAlmostEqual(np.mean([r["error"] for r in rows]), 31041.70878)
        self.assertAlmostEqual(np.mean([r["weekday_error"] for r in rows]), 30922)
        _, history = data("history")
        series = np.vstack([history, actual])
        for row in rows:
            column = PAGES.index(row["article"])
            day = dates.index(row["date"])
            cutoff = len(history) + day - day % HORIZON
            same_days = series[cutoff - 28 + day % 7:cutoff:7, column]
            self.assertEqual(len(same_days), 4)
            self.assertEqual(row["weekday"], np.median(same_days))


if __name__ == "__main__":
    unittest.main()
