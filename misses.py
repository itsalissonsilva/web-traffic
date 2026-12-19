"""Find the largest absolute errors in a saved forecast and compare the same rows."""
import argparse

import numpy as np

from fetch import PAGES
from horizons import load_test_forecasts
from models import HORIZON


BASELINE = "Weekday median"


def largest_misses(dates, pages, actual, forecast, weekday, top):
    """Rank individual article dates by model error, keeping input order for ties."""
    actual, forecast, weekday = (np.asarray(p, dtype=float) for p in (actual, forecast, weekday))
    for panel in (actual, forecast, weekday):
        if panel.shape != (len(dates), len(pages)):
            raise ValueError("Expected one row per date and one column per article")
        if not np.isfinite(panel).all() or (panel < 0).any():
            raise ValueError("Expected finite, nonnegative counts")
    if not 1 <= top <= actual.size:
        raise ValueError(f"Choose between 1 and {actual.size} predictions")

    errors = np.abs(forecast - actual)
    indices = np.argsort(-errors, axis=None, kind="stable")[:top]
    rows = []
    for index in indices:
        day, article = divmod(int(index), len(pages))
        observed = actual[day, article]
        baseline = weekday[day, article]
        rows.append(dict(date=dates[day], article=pages[article], lead=day % HORIZON + 1,
                         actual=observed, forecast=forecast[day, article], weekday=baseline,
                         error=errors[day, article], weekday_error=abs(baseline - observed)))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="TimesFM 2.5", help="Name in the saved test results")
    parser.add_argument("--top", type=int, default=5, help="Number of article dates to display")
    args = parser.parse_args()
    dates, actual, forecasts = load_test_forecasts()
    weekday = forecasts.pop(BASELINE)
    if args.model not in forecasts:
        parser.error("Choose a model from " + ", ".join(forecasts))
    forecast = forecasts[args.model]
    try:
        rows = largest_misses(dates, PAGES, actual, forecast, weekday, args.top)
    except ValueError as error:
        parser.error(str(error))

    print(f"{args.model} vs. the four-week weekday median, in pageviews")
    print(f"{'Date':10}  {'Article':30} {'Day':>3} {'Actual':>8} {'Model':>10} {'Baseline':>9}"
          f" {'|Model error|':>13} {'|Baseline error|':>16}")
    for row in rows:
        print(f"{row['date']}  {row['article']:30} {row['lead']:3} {row['actual']:8,.0f}"
              f" {row['forecast']:10,.2f} {row['weekday']:9,.1f} {row['error']:13,.2f}"
              f" {row['weekday_error']:16,.2f}")
    print(f"\n{'Predictions':16} {'Count':>7} {'Model MAE':>12} {'Baseline MAE':>14}")
    print(f"{'Largest misses':16} {len(rows):7,} {np.mean([r['error'] for r in rows]):12,.2f}"
          f" {np.mean([r['weekday_error'] for r in rows]):14,.2f}")
    print(f"{'Full test set':16} {actual.size:7,} {np.abs(forecast - actual).mean():12,.2f}"
          f" {np.abs(weekday - actual).mean():14,.2f}")


if __name__ == "__main__":
    main()
