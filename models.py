"""Direct 14-day forecasts. Every feature is calculated from a history prefix."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HORIZON = 14
WINDOWS = 12
BLOCK = HORIZON * WINDOWS
LEADS = np.arange(HORIZON)


def baselines(history):
    weeks = history[-28:].reshape(4, 7, -1)
    return {
        "Last day": np.repeat(history[-1:], HORIZON, axis=0),
        "Last week": weeks[-1, LEADS % 7],
        "Weekday median": np.median(weeks, axis=0)[LEADS % 7],
    }


def features(history, weekday):
    """Log ratios to each page's 28-day median make different traffic levels comparable."""
    level = np.log1p(np.median(history[-28:], axis=0))
    recent = np.log1p(history[-84:]) - level
    weeks = recent.reshape(12, 7, -1)
    dow = (weekday + LEADS[:, None]) % 7
    weekday_effect = np.median(weeks, axis=0)
    annual = np.log1p(history[-392:-350])
    year_level = np.median(annual[:28], axis=0)
    year_change = annual[28:] - year_level
    prior_weeks = annual[:28].reshape(4, 7, -1)
    matching = np.median(prior_weeks, axis=0)[LEADS % 7]
    columns = {
        "Lead": LEADS[:, None] + 1,
        "Weekday": dow,
        "Weekend": dow >= 5,
        "Page level": level,
        "Yesterday": recent[-1],
        "Last week": weeks[-1, LEADS % 7],
        "Four-week pattern": np.median(weeks[-4:], axis=0)[LEADS % 7],
        "Twelve-week pattern": weekday_effect[LEADS % 7],
        "Seven-day level": np.median(recent[-7:], axis=0),
        "Fourteen-day level": np.median(recent[-14:], axis=0),
        "Earlier level": np.median(recent[:-28], axis=0),
        "Dispersion": np.median(np.abs(recent[-28:]), axis=0),
        "Weekly amplitude": np.ptp(weekday_effect, axis=0),
        "Annual lag": year_change,
        "Annual surprise": annual[28:] - matching,
        "Annual week": np.repeat(np.median(year_change.reshape(2, 7, -1), axis=1), 7, axis=0),
    }
    matrix = np.stack(np.broadcast_arrays(*columns.values()), axis=-1)
    return matrix.reshape(-1, len(columns)), level, list(columns)


def design(values, dates, origins):
    blocks, targets, levels = [], [], []
    for start in origins:
        x, level, names = features(values[:start], dates[start].weekday())
        blocks.append(x)
        levels.append(np.broadcast_to(level, (HORIZON, len(level))))
        targets.append(values[start:start + HORIZON])
    return np.vstack(blocks), np.vstack(levels), np.vstack(targets), names


def fit_models(values, dates, first_origin):
    # Four days between training origins lets each weekday serve as a forecast cutoff.
    origins = range(392, first_origin - HORIZON + 1, 4)
    train, level, actual, names = design(values, dates, origins)
    target = (np.log1p(actual) - level).ravel()
    annual_start = names.index("Annual lag")
    models = {}
    for name, width, model in [
        ("Ridge", annual_start, make_pipeline(StandardScaler(), Ridge(alpha=100))),
        ("Boosted trees", annual_start, tree()),
        ("Trees + annual lags", len(names), tree()),
    ]:
        model.fit(train[:, :width], target)
        models[name] = (model, width)
    return models


def tree():
    return HistGradientBoostingRegressor(
        loss="absolute_error", learning_rate=0.08, max_iter=100, max_leaf_nodes=15,
        min_samples_leaf=80, early_stopping=False, random_state=42,
    )


def forecast(values, dates, first_origin, models):
    origins = range(first_origin, first_origin + BLOCK, HORIZON)
    matrix, level, actual, _ = design(values, dates, origins)
    simple = [baselines(values[:i]) for i in origins]
    results = {name: np.vstack([block[name] for block in simple]) for name in simple[0]}
    for name, (model, width) in models.items():
        raw = model.predict(matrix[:, :width]).reshape(level.shape)
        results[name] = np.maximum(0, np.expm1(level + raw))
    return actual, results, matrix, level


def errors(actual, pred):
    total = actual + pred
    return np.divide(200 * np.abs(actual - pred), total, out=np.zeros_like(total), where=total > 0)


def metrics(actual, pred):
    diff = actual - pred
    smape = errors(actual, pred)
    return {
        "smape": float(smape.mean()),
        "mae": float(np.abs(diff).mean()),
        "rmse": float(np.sqrt(np.mean(diff ** 2))),
        "by_window": smape.reshape(WINDOWS, -1).mean(axis=1).tolist(),
        "by_page": smape.mean(axis=0).tolist(),
    }
