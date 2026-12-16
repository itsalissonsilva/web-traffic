"""Replay AI-proposed changes on validation forecasts and keep improvements only."""
import argparse
import csv
import hashlib
import json

import numpy as np

from fetch import HERE, PAGES, RESULTS
from models import HORIZON, BLOCK, metrics
from run import data


def read_forecasts(stage):
    with (RESULTS / f"{stage}-predictions.csv").open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source)
        rows = list(reader)
    if [row["article"] for row in rows] != list(PAGES) * BLOCK:
        raise ValueError("Unexpected forecast panel")
    return {name: np.array([float(row[name]) for row in rows]).reshape(BLOCK, -1)
            for name in reader.fieldnames[2:]}


def annual_profile(history, lookback, clip=None):
    # Shift by 52 weeks so weekdays line up, then rescale by each page's recent traffic.
    last_year = history[-364 - lookback:-364]
    scale = np.median((history[-lookback:] + 1) / (last_year + 1), axis=0)
    rescaled = (history[-364:-364 + HORIZON] + 1) * scale - 1
    if clip is not None:
        # A one-day shock last year should have limited influence this year.
        typical = np.median(history[-28:].reshape(4, 7, -1), axis=0)
        anchor = np.tile(typical, (2, 1))
        rescaled = np.clip(rescaled, anchor / clip, anchor * clip)
    return np.maximum(0, rescaled)


def candidate(history, reference, incumbent, config):
    if config["signal"] == "ridge":
        return reference["Ridge"]
    if config["signal"] == "disagreement":
        trees = reference["Trees + annual lags"]
        ridge = reference["Ridge"]
        gap = 200 * np.abs(trees - ridge) / np.maximum(trees + ridge, 1)
        return np.where(gap > config["threshold"], trees, incumbent)
    if config["signal"] == "first_day":
        revised = incumbent.copy()
        revised[0] = reference["Boosted trees"][0]
        return revised
    if config["signal"] == "annual":
        return annual_profile(history, config["days"], config.get("clip"))
    if config["signal"] == "weekly_shift":
        # Demand must shift over the entire matched week before adjusting the level.
        last_year = history[-364:-364 + HORIZON]
        prior = np.median(history[-392:-364], axis=0)
        ratio = np.median(last_year.reshape(2, 7, -1), axis=1) / np.maximum(1, prior)
        shift = np.repeat(np.clip(ratio, .55, 1.45), 7, axis=0)
        proposal = annual_profile(history, config["days"], config["clip"])
        return np.where(np.abs(shift - 1) >= config["threshold"], proposal, incumbent)
    raise ValueError("Unknown proposal")


def apply(values, reference, incumbent, config):
    proposed = []
    for i in range(0, BLOCK, HORIZON):
        current = {k: v[i:i + HORIZON] for k, v in reference.items()}
        prefix = values[:len(values) - BLOCK + i]
        new = candidate(prefix, current, incumbent[i:i + HORIZON], config)
        weight = config["weight"]
        proposed.append((1 - weight) * incumbent[i:i + HORIZON] + weight * new)
    return np.vstack(proposed)


def study():
    _, values = data("history")
    reference = read_forecasts("validation")
    actual = reference.pop("actual")
    np.testing.assert_array_equal(actual, values[-BLOCK:])
    incumbent = reference["Trees + annual lags"]
    best = metrics(actual, incumbent)
    baseline = best["smape"]
    accepted, trials = [], []
    for proposal in json.loads((HERE / "proposals.json").read_text(encoding="utf-8")):
        prediction = apply(values, reference, incumbent, proposal)
        score = metrics(actual, prediction)
        keep = score["smape"] < best["smape"]
        improvements = np.array(score["by_window"]) < best["by_window"]
        if keep:
            best, incumbent = score, prediction
            accepted.append(proposal)
        trials.append(dict(name=proposal["name"], score=score["smape"], mae=score["mae"],
                           windows_won=int(improvements.sum()), by_window=score["by_window"],
                           keep=keep, best_so_far=best["smape"]))
        print(proposal["name"], round(score["smape"], 5), "keep" if keep else "discard",
              int(improvements.sum()), "windows improved, December", round(score["by_window"][-1], 3))
    report = dict(starting_smape=baseline, trials=trials, accepted=accepted, final=best)
    (RESULTS / "research-log.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


def confirm():
    _, history = data("history")
    dates, test = data("test")
    values = np.vstack([history, test])
    log = (RESULTS / "research-log.json").read_text(encoding="utf-8").encode("utf-8")
    chosen = json.loads(log)["accepted"]
    reference = read_forecasts("test")
    actual = reference.pop("actual")
    np.testing.assert_array_equal(actual, test)
    final = reference["Trees + annual lags"]
    for proposal in chosen:
        final = apply(values, reference, final, proposal)
    reference["Autoresearch"] = final
    report = dict(research_sha256=hashlib.sha256(log).hexdigest(),
                  scores={name: metrics(test, pred) for name, pred in reference.items()})
    (RESULTS / "confirmation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")
    with (RESULTS / "final.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["date", "article", "actual", "prediction"])
        for i, d in enumerate(dates):
            for j, page in enumerate(PAGES):
                writer.writerow([d, page, int(test[i, j]), round(final[i, j], 4)])
    for name, result in report["scores"].items():
        print(name, *(round(result[k], 4) for k in ["smape", "mae", "rmse"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("study", "confirm"))
    if parser.parse_args().stage == "study":
        study()
    else:
        confirm()
