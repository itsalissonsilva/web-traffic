"""Recompute the published trial metrics without changing the saved decisions."""
import hashlib
import json

import numpy as np

from autoresearch import apply, read_forecasts
from fetch import HERE, PAGES, RESULTS
from models import BLOCK, HORIZON, errors, metrics
from run import data


def describe(name, actual, forecast, previous=None):
    scores = metrics(actual, forecast)
    wins = "-" if previous is None else sum(a < b for a, b in zip(scores["by_window"], previous["by_window"]))
    print(f'{name:36s} {scores["smape"]:8.3f}% {scores["mae"]:8.2f} {scores["rmse"]:9.2f} {wins:>3}')
    return scores


def disagreement_scores(actual, reference, accepted):
    rules = {p["signal"]: p for p in accepted}
    trees, ridge = reference["Trees + annual lags"], reference["Ridge"]
    weight = rules["ridge"]["weight"]
    blend = (1 - weight) * trees + weight * ridge
    gap = 200 * np.abs(trees - ridge) / np.maximum(trees + ridge, 1)
    subset = gap > rules["disagreement"]["threshold"]
    print("Large disagreements, count and sMAPE for trees and blend:",
          subset.sum(), errors(actual, trees)[subset].mean(), errors(actual, blend)[subset].mean())


def review():
    raw = (RESULTS / "research-log.json").read_text(encoding="utf-8")
    log = json.loads(raw)
    confirmation = json.loads((RESULTS / "confirmation.json").read_text(encoding="utf-8"))
    if hashlib.sha256(raw.encode()).hexdigest() != confirmation["research_sha256"]:
        raise ValueError("The trial log differs from the one used for the test run")
    proposals = json.loads((HERE / "proposals.json").read_text(encoding="utf-8"))
    _, history = data("history")
    reference = read_forecasts("validation")
    actual = reference.pop("actual")
    np.testing.assert_array_equal(actual, history[-BLOCK:])
    current = reference["Trees + annual lags"]
    print("2025 validation                          sMAPE      MAE      RMSE  wins")
    best = describe("Trees with annual lags", actual, current)
    accepted = []
    for proposal, trial in zip(proposals, log["trials"], strict=True):
        candidate = apply(history, reference, current, proposal)
        scores = describe(proposal["name"], actual, candidate, best)
        np.testing.assert_allclose(scores["by_window"], trial["by_window"])
        if (scores["smape"] < best["smape"]) != trial["keep"]:
            raise ValueError(f'Decision changed for {proposal["name"]}')
        if trial["keep"]:
            current, best = candidate, scores
            accepted.append(proposal)
    if accepted != log["accepted"]:
        raise ValueError("The accepted proposals no longer match the log")

    disagreement_scores(actual, reference, accepted)

    # After scoring, inspect the effect of each accepted rule in its original order.
    # No rule is selected, removed or retuned using the test scores.
    dates, actual = data("test")
    values = np.vstack([history, actual])
    reference = read_forecasts("test")
    np.testing.assert_array_equal(actual, reference.pop("actual"))
    annual = reference["Trees + annual lags"]
    current = annual
    print("2026 cumulative changes                 sMAPE      MAE      RMSE  wins")
    previous = describe("Trees with annual lags", actual, current)
    for proposal in accepted:
        before = current
        current = apply(values, reference, current, proposal)
        previous = describe(proposal["name"], actual, current, previous)
        if proposal["signal"] == "first_day":
            for name, pred in [("Before", before), ("After", current)]:
                first_day = errors(actual[::HORIZON], pred[::HORIZON])
                print(name, "day-one rule:", first_day.size, "forecasts, sMAPE", first_day.mean(),
                      "January 15 Photosynthesis", pred[HORIZON, PAGES.index("Photosynthesis")])
    np.testing.assert_allclose(previous["by_window"], confirmation["scores"]["Autoresearch"]["by_window"])
    disagreement_scores(actual, reference, accepted)
    include = np.repeat([d.isoformat() != "2026-04-09" for d in dates[::HORIZON]], HORIZON)
    for name, forecast in [("Annual trees", annual), ("AI-assisted", current)]:
        print(name, "sMAPE excluding April 9 period", errors(actual[include], forecast[include]).mean())


if __name__ == "__main__":
    review()
