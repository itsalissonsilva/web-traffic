"""Collect the fixed English Wikipedia panel used in Web Traffic Forecasting."""
import argparse
import csv
from datetime import date, timedelta
import json
from pathlib import Path
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
PAGES = (
    "Machine_learning", "Artificial_intelligence", "Python_(programming_language)",
    "JavaScript", "Linux", "Computer_science", "Internet", "Cryptography",
    "Photosynthesis", "Mitosis", "Cellular_respiration", "DNA", "Atom", "Statistics",
    "Periodic_table", "Pythagorean_theorem",
    "Solar_System", "Earth", "Moon", "Sun", "Mars", "Jupiter", "Saturn", "Black_hole",
    "Brazil", "São_Paulo", "Rio_de_Janeiro", "Argentina", "Japan", "Canada", "London", "Paris",
    "Chess", "Tennis", "Basketball", "Baseball", "Cricket", "Volleyball", "Golf", "Swimming_(sport)",
    "Pizza", "Coffee", "Chocolate", "Piano", "Guitar", "Jazz", "Cat", "Dog",
)
PERIODS = {
    "history": (date(2023, 1, 1), date(2025, 12, 31)),
    "test": (date(2026, 1, 1), date(2026, 6, 17)),
}


def collect(page, days):
    url = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
           f"en.wikipedia.org/all-access/user/{quote(page, safe='')}/daily/"
           f"{days[0]:%Y%m%d}/{days[-1]:%Y%m%d}")
    request = Request(url, headers={
        "User-Agent": "AlissonPortfolioForecast/1.0 (https://itsalissonsilva.github.io/)"
    })
    for attempt in range(4):
        try:
            with urlopen(request, timeout=45) as response:
                items = json.load(response)["items"]
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    if [item["timestamp"] for item in items] != [d.strftime("%Y%m%d00") for d in days]:
        raise ValueError(f"Incomplete dates for {page}")
    return [int(item["views"]) for item in items]


def fetch(period):
    start, end = PERIODS[period]
    days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    counts = []
    for page in PAGES:
        counts.append(collect(page, days))
        print(f"{len(counts)}/{len(PAGES)} {page}", flush=True)
    DATA.mkdir(exist_ok=True)
    path = DATA / f"{period}.csv"
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(["date", *PAGES])
        writer.writerows(zip(days, *counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("period", choices=PERIODS)
    fetch(parser.parse_args().period)
