"""Regenerate the figures in the web traffic write-up from the recorded forecasts."""
import csv
from datetime import date
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import numpy as np
from scipy.interpolate import PchipInterpolator

from fetch import DATA, HERE, RESULTS
from run import prediction_rows

ASSETS = HERE / "figures"
BLUE, ORANGE, GREEN = "#1f77b4", "#d55e00", "#168368"
plt.rcParams.update({"font.size": 11, "axes.titlepad": 11, "axes.axisbelow": True,
                     "legend.fontsize": 10, "lines.linewidth": 2.1})


def figure(title, ylabel="Daily pageviews", height=3.8):
    fig, ax = plt.subplots(figsize=(9, height), layout="constrained")
    ax.set(title=title, ylabel=ylabel)
    ax.grid(alpha=.22)
    if ylabel == "Daily pageviews":
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    return fig, ax


def save(fig, name):
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / f"wiki-{name}.png", dpi=160)
    plt.close(fig)


def daily_axis(ax, dates, step):
    ax.set_xticks(dates[::step])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.margins(x=.025)


def portfolio_card():
    articles = {"Photosynthesis", "Mitosis", "Cellular_respiration", "DNA"}
    totals = {}
    for row in prediction_rows(RESULTS / "final.csv", "test"):
        if row["article"] in articles and "2026-01-29" <= row["date"] <= "2026-03-25":
            day = date.fromisoformat(row["date"])
            totals.setdefault(day, np.zeros(2))
            totals[day] += [int(row["actual"]), float(row["prediction"])]
    dates = sorted(totals)
    # Round the turns between days without changing daily totals or overshooting peaks.
    days = mdates.date2num(dates)
    curve_days = np.linspace(days[0], days[-1], 24 * (len(days) - 1) + 1)
    curve = PchipInterpolator(days, [totals[d] for d in dates])
    actual, forecast = curve(curve_days).T
    with plt.rc_context({"font.family": "DejaVu Serif", "axes.labelweight": "bold",
                         "axes.labelsize": 13, "legend.fontsize": 11}):
        fig, ax = plt.subplots(figsize=(9, 4.45), layout="constrained")
        ax.plot(curve_days, actual, color="#0067ed", lw=2.1, label="Actual traffic")
        ax.plot(curve_days, forecast, color="#fa5309", lw=2.1, label="Predicted traffic")
        daily_axis(ax, days, 7)
        ax.set(ylim=(2900, 7200), ylabel="Daily pageviews")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.legend(loc="upper right", facecolor="white", framealpha=1, borderpad=.55)
        save(fig, "traffic")


def exploration():
    with (DATA / "history.csv").open(encoding="utf-8", newline="") as stream:
        train = [row for row in csv.DictReader(stream) if row["date"] < "2025-07-17"]
    dates = [date.fromisoformat(r["date"]) for r in train]
    days = np.array([d.weekday() for d in dates])
    fig, ax = figure("Typical week by Wikipedia article", "Share of daily median (%)")
    for article, marker, color in [("Photosynthesis", "o", BLUE), ("Chess", "s", ORANGE),
                                   ("Machine_learning", "^", GREEN)]:
        y = np.array([int(row[article]) for row in train])
        profile = [100 * np.median(y[days == i]) / np.median(y) for i in range(7)]
        ax.plot(range(7), profile, marker=marker, label=article.replace("_", " "), color=color)
    ax.axhline(100, linestyle="--", lw=1, color=".45")
    ax.set_xticks(range(7), ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])
    ax.legend(ncol=3, loc="lower left")
    save(fig, "weekday")

    sample = [r for r in train if "2024-11-01" <= r["date"] <= "2024-12-15"]
    dates = [date.fromisoformat(row["date"]) for row in sample]
    views = [int(row["Chess"]) for row in sample]
    fig, ax = figure("Chess on English Wikipedia, November and December 2024", height=3.3)
    ax.plot(dates, views, color=BLUE, marker="o", ms=3)
    peak = int(np.argmax(views))
    ax.annotate(f"Nov 25  ·  {views[peak]:,} views", (dates[peak], views[peak]),
                xytext=(24, -10), textcoords="offset points", arrowprops={"arrowstyle": "->"})
    daily_axis(ax, dates, 7)
    save(fig, "chess")


def forecast_plot(data, article, start, end, lines, name, title, step=2):
    sample = [r for r in data if r["article"] == article and start <= r["date"] <= end]
    dates = [date.fromisoformat(r["date"]) for r in sample]
    fig, ax = figure(title, height=4.2)
    for column, label, color, style in lines:
        ax.plot(dates, [float(r[column]) for r in sample], label=label, color=color,
                ls=style, marker="o" if column == "actual" else None, ms=4)
    ax.margins(y=.28 if len(lines) > 2 else .18)
    if len(dates) == 28:
        ax.axvline(dates[14], color=".3", lw=1, linestyle=":")
        ax.text(dates[14], .97, "  Forecast updated", va="top", transform=ax.get_xaxis_transform(), fontsize=10)
    daily_axis(ax, dates, step)
    ax.legend(loc="upper left", ncol=2)
    save(fig, name)


def model_comparisons():
    validation = prediction_rows(RESULTS / "validation-predictions.csv", "validation")
    actual = ("actual", "Observed", BLUE, "-")
    median = ("Weekday median", "Four-week median", GREEN, "-.")
    forecast_plot(validation, "Machine_learning", "2025-10-09", "2025-10-22",
                  [actual, ("Last day", "Last day", ".4", ":"),
                   ("Last week", "Last week", ORANGE, "--"), median],
                  "baselines", "Machine learning, October 9–22, 2025")
    fig, ax = figure("Validation error over 100 boosting rounds", "sMAPE (%)")
    curves = json.loads((RESULTS / "convergence.json").read_text())
    for (name, curve), color, style in zip(curves.items(), [ORANGE, BLUE], ["--", "-"]):
        ax.plot(range(1, len(curve) + 1), curve, color=color, ls=style, label=name)
    ax.set_xlabel("Boosting round")
    ax.legend()
    save(fig, "convergence")
    forecast_plot(validation, "Photosynthesis", "2025-12-18", "2025-12-31",
                  [actual, median, ("Trees + annual lags", "Trees with annual lags", ORANGE, "--")],
                  "december", "Photosynthesis, December 18–31, 2025")
    final = prediction_rows(RESULTS / "final.csv", "test")
    lines = [actual, ("prediction", "Forecast", ORANGE, "--")]
    forecast_plot(final, "Photosynthesis", "2026-01-01", "2026-01-28", lines,
                  "january", "Photosynthesis, first two forecasts of 2026", step=4)
    forecast_plot(final, "Moon", "2026-03-26", "2026-04-08", lines,
                  "moon", "Moon, March 26 – April 8, 2026")


def foundation_models():
    validation = prediction_rows(RESULTS / "foundation-validation-predictions.csv", "validation")
    sample = [r for r in validation
              if r["article"] == "Photosynthesis" and r["date"] >= "2025-12-18"]
    dates = [date.fromisoformat(row["date"]) for row in sample]
    observed = [int(row["actual"]) for row in sample]
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.1), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Photosynthesis, December 18–31, 2025")
    for ax, model, color in zip(axes, ["Chronos-2", "TimesFM 2.5"], [ORANGE, GREEN]):
        lower, median, upper = np.array([
            [float(r[f"{model} {q}"]) for r in sample] for q in ("p10", "p50", "p90")
        ])
        ax.plot(dates, observed, color=BLUE, marker="o", ms=4, label="Observed")
        ax.plot(dates, median, color=color, linestyle="--", label=f"{model} median")
        ax.fill_between(dates, lower, upper, color=color, alpha=.16, label="80% interval")
        ax.set_ylabel("Daily pageviews")
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.grid(alpha=.22)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False)
    daily_axis(axes[-1], dates, 2)
    save(fig, "intervals")


def experiments():
    log = json.loads((RESULTS / "research-log.json").read_text())
    trials = log["trials"]
    fig, ax = figure("AI-assisted experiments on the 2025 validation periods", "sMAPE (%)", 3.6)
    ax.step(range(7), [log["starting_smape"]] + [t["best_so_far"] for t in trials],
            color=BLUE, lw=2, where="post", label="Best so far")
    for keep, marker, color, label in [(True, "o", BLUE, "Kept"), (False, "x", ORANGE, "Discarded")]:
        points = [(i, t["score"]) for i, t in enumerate(trials, 1) if t["keep"] == keep]
        ax.scatter(*zip(*points), marker=marker, s=65, color=color, label=label, zorder=4)
    ax.set_xticks(range(7), ["Start", "Ridge\nblend", "Annual\nprofile", "Capped\nprofile",
                             "Weekly\nshift", "Model\ngap", "First\nday"])
    ax.legend(loc="upper right")
    save(fig, "trials")

    test = json.loads((RESULTS / "confirmation.json").read_text())["scores"]
    test.update(json.loads((RESULTS / "foundation.json").read_text())["test"])
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True, sharey=True, layout="constrained")
    fig.suptitle("Error by two-week test period, January–June 2026")
    groups = [
        [("Weekday median", "Four-week median", GREEN, "-."),
         ("Trees + annual lags", "Trees with annual lags", BLUE, "-")],
        [("Chronos-2", "Chronos-2", "#80549a", "-."),
         ("TimesFM 2.5", "TimesFM 2.5", "#008593", "-")],
    ]
    for ax, group in zip(axes, groups):
        for model, label, color, style in group + [("Autoresearch", "AI-assisted forecast", ORANGE, "--")]:
            ax.plot(range(1, 13), test[model]["by_window"], color=color, ls=style, label=label,
                    marker="o" if model == "Autoresearch" else None, ms=4)
        ax.set_ylabel("sMAPE (%)")
        ax.set_xticks(range(1, 13))
        ax.grid(alpha=.22)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3, frameon=False)
    axes[-1].set_xlabel("Forecast period")
    save(fig, "test")


if __name__ == "__main__":
    portfolio_card()
    exploration()
    model_comparisons()
    foundation_models()
    experiments()
