"""Reproduce the Wikipedia traffic experiment from fixed local CSV snapshots."""
import argparse
import csv
from datetime import date, timedelta
import json

import numpy as np
from threadpoolctl import threadpool_limits

from fetch import DATA, PAGES, PERIODS, RESULTS
from models import BLOCK, HORIZON, errors, fit_models, forecast, metrics


def data(period):
    start, end = PERIODS[period]
    with (DATA / f"{period}.csv").open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source)
        if next(reader) != ["date", *PAGES]:
            raise ValueError("Article list changed")
        rows = list(reader)
    dates = [date.fromisoformat(row[0]) for row in rows]
    if dates != [start + timedelta(days=i) for i in range((end - start).days + 1)]:
        raise ValueError("Expected a complete daily panel")
    values = np.array([row[1:] for row in rows], dtype=float)
    if values.shape != (len(dates), len(PAGES)) or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Expected finite, nonnegative daily counts for all pages")
    return dates, values


def save_forecasts(stage, dates, actual, predictions):
    RESULTS.mkdir(exist_ok=True)
    with (RESULTS / f"{stage}-predictions.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["date", "article", "actual", *predictions])
        for i, d in enumerate(dates):
            for j, page in enumerate(PAGES):
                writer.writerow([d, page, int(actual[i, j]), *(round(p[i, j], 4) for p in predictions.values())])


def prediction_rows(path, stage):
    """Check the date and article of every row before reshaping or plotting it."""
    if stage not in ("validation", "test"):
        raise ValueError(f"Unknown forecast split {stage!r}")
    period = "history" if stage == "validation" else "test"
    start = PERIODS[period][1] - timedelta(days=BLOCK - 1)
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        fields = reader.fieldnames or []
        if (fields[:3] != ["date", "article", "actual"] or len(fields) < 4
                or not all(fields) or len(set(fields)) != len(fields)):
            raise ValueError(f"{path.name}: invalid prediction header")
        rows = list(reader)

    expected = BLOCK * len(PAGES)
    if len(rows) != expected:
        raise ValueError(f"{path.name}: expected {expected} forecasts, found {len(rows)}")
    for i, row in enumerate(rows):
        day, page = divmod(i, len(PAGES))
        date_key = (start + timedelta(days=day)).isoformat()
        if (row["date"], row["article"]) != (date_key, PAGES[page]):
            raise ValueError(f"{path.name} row {i + 2}: expected {date_key} for {PAGES[page]}, "
                             f"found {row['date']} for {row['article']}")
        if None in row or None in row.values():
            raise ValueError(f"{path.name} row {i + 2}: wrong number of columns")
    return rows


def diagnose(actual, models, matrix, levels):
    """Track the fitted trees' validation errors at each boosting iteration."""
    curves = {}
    for name, (model, width) in models.items():
        if not hasattr(model, "staged_predict"):
            continue
        curves[name] = []
        for raw in model.staged_predict(matrix[:, :width]):
            pred = np.maximum(0, np.expm1(levels + raw.reshape(levels.shape)))
            curves[name].append(float(errors(actual, pred).mean()))
    (RESULTS / "convergence.json").write_text(json.dumps(curves, indent=2) + "\n", encoding="utf-8", newline="\n")


def run(stage):
    dates, values = data("history")
    if stage == "test":
        new_dates, observed = data("test")
        dates.extend(new_dates)
        values = np.vstack([values, observed])
    start = len(dates) - BLOCK
    models = fit_models(values[:start], dates[:start], start)
    actual, predictions, matrix, levels = forecast(values, dates, start, models)
    RESULTS.mkdir(exist_ok=True)
    if stage == "validation":
        diagnose(actual, models, matrix, levels)
    save_forecasts(stage, dates[start:], actual, predictions)
    scores = {name: metrics(actual, pred) for name, pred in predictions.items()}
    report = dict(origins=[d.isoformat() for d in dates[start::HORIZON]],
                  end=dates[-1].isoformat(), scores=scores)
    (RESULTS / f"{stage}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    for name, score in scores.items():
        print(name, *(round(score[k], 3) for k in ["smape", "mae", "rmse"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("validation", "test"))
    with threadpool_limits(limits=1):
        run(parser.parse_args().stage)
