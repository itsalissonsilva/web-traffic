"""Check the forecast day at each window boundary and the pooled test scores."""
import csv
import json
import unittest

import numpy as np

from fetch import PAGES, RESULTS
from horizons import by_lead, report
from models import HORIZON, WINDOWS


class ForecastLeads(unittest.TestCase):
    def test_first_and_last_day_across_two_windows(self):
        actual = np.zeros((2 * HORIZON, 2), dtype=int)
        prediction = actual.copy()
        prediction[0, 0] = 3
        prediction[HORIZON, 1] = 4
        prediction[-1, 0] = 8
        rows = by_lead(actual, prediction)
        self.assertEqual([r["lead"] for r in rows], list(range(1, HORIZON + 1)))
        self.assertEqual(rows[0], dict(lead=1, count=4, smape=100, mae=1.75, rmse=2.5))
        self.assertTrue(all(r["mae"] == 0 for r in rows[1:-1]))
        self.assertEqual(rows[-1], dict(lead=HORIZON, count=4, smape=50, mae=2, rmse=4))

    def test_require_complete_matching_panels(self):
        panel = np.zeros((HORIZON, 2))
        with self.assertRaises(ValueError):
            by_lead(panel[:-1], panel[:-1])
        with self.assertRaises(ValueError):
            by_lead(panel, panel[:, :1])
        for value in (np.nan, np.inf, -1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                by_lead(panel, np.full_like(panel, value))

    def test_recover_published_test_scores(self):
        scores = json.loads((RESULTS / "confirmation.json").read_text(encoding="utf-8"))["scores"]
        scores.update(json.loads((RESULTS / "foundation.json").read_text(encoding="utf-8"))["test"])
        rows = list(report())
        self.assertEqual({r["model"] for r in rows}, set(scores))
        for name, expected in scores.items():
            with self.subTest(model=name):
                group = [r for r in rows if r["model"] == name]
                self.assertEqual([r["lead"] for r in group], list(range(1, HORIZON + 1)))
                self.assertEqual([r["weekday"] for r in group], "Thu Fri Sat Sun Mon Tue Wed".split() * 2)
                self.assertTrue(all(r["count"] == WINDOWS * len(PAGES) for r in group))
                for metric in ("mae", "smape", "rmse"):
                    values = np.array([r[metric] for r in group])
                    pooled = np.sqrt(np.mean(values ** 2)) if metric == "rmse" else values.mean()
                    self.assertAlmostEqual(pooled, expected[metric], delta=1e-4)

        with (RESULTS / "horizons.csv").open(encoding="utf-8", newline="") as src:
            for saved, row in zip(csv.DictReader(src), rows, strict=True):
                for key in ("model", "weekday", "lead", "count"):
                    self.assertEqual(saved[key], str(row[key]))
                for key in ("mae", "smape", "rmse"):
                    self.assertAlmostEqual(float(saved[key]), row[key], delta=1e-6)


if __name__ == "__main__":
    unittest.main()
