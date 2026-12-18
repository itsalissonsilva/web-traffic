"""Compare test forecasts at each lead from one to fourteen days ahead."""
import argparse
import csv

import numpy as np

from autoresearch import read_forecasts
from fetch import RESULTS
from models import HORIZON, errors
from run import data, prediction_rows


def load_test_forecasts():
    """Match each model to the same observed counts, including the two medians."""
    dates, actual = data("test")
    forecasts = read_forecasts("test")
    if not np.array_equal(forecasts.pop("actual"), actual):
        raise ValueError("Test counts differ from the fitted models' panel")
    sources = {
        "foundation-test-predictions.csv": {"Chronos-2": "Chronos-2 p50", "TimesFM 2.5": "TimesFM 2.5 p50"},
        "final.csv": {"Autoresearch": "prediction"},
    }
    for filename, columns in sources.items():
        rows = prediction_rows(RESULTS / filename, "test")
        if not np.array_equal([float(row["actual"]) for row in rows], actual.ravel()):
            raise ValueError(f"Test counts differ from {filename}")
        for name, column in columns.items():
            forecasts[name] = np.array([row[column] for row in rows], dtype=float).reshape(actual.shape)
    return dates, actual, forecasts


def by_lead(actual, predicted):
    """Pool the same forecast day across all windows and articles."""
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if (actual.ndim != 2 or actual.shape != predicted.shape or not actual.size
            or len(actual) % HORIZON):
        raise ValueError("Expected matching daily panels with complete forecast windows")
    for panel in (actual, predicted):
        if not np.isfinite(panel).all() or (panel < 0).any():
            raise ValueError("Expected finite, nonnegative counts")
    result = []
    for offset in range(HORIZON):
        observed = actual[offset::HORIZON]
        estimate = predicted[offset::HORIZON]
        diff = estimate - observed
        result.append(dict(lead=offset + 1, count=observed.size,
                           smape=errors(observed, estimate).mean(),
                           mae=np.abs(diff).mean(), rmse=np.sqrt(np.mean(diff ** 2))))
    return result


def report():
    dates, actual, forecasts = load_test_forecasts()
    weekdays = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
    for name, predicted in forecasts.items():
        for row in by_lead(actual, predicted):
            weekday = weekdays[dates[row["lead"] - 1].weekday()]
            yield dict(model=name, weekday=weekday, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="Replace results/horizons.csv")
    args = parser.parse_args()
    rows = list(report())
    print(f"{'Model':22} {'Day':>3}  Weekday  {'Count':>5}  {'sMAPE':>8}  {'MAE':>8}  {'RMSE':>9}")
    for r in rows:
        print(f"{r['model']:22} {r['lead']:3}  {r['weekday']:>7}  {r['count']:5}  "
              f"{r['smape']:7.3f}%  {r['mae']:8.2f}  {r['rmse']:9.2f}")
    if args.save:
        with (RESULTS / "horizons.csv").open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: f"{v:.6f}" if k in ("smape", "mae", "rmse") else v
                                 for k, v in row.items()})


if __name__ == "__main__":
    main()
