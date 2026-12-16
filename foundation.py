"""Zero-shot forecasts on the same 48 articles and 14-day cutoffs as the fitted models."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from checkpoints import CHECKPOINTS, digest
from fetch import PAGES, RESULTS
from models import BLOCK, HORIZON, metrics
from run import data, save_forecasts

CONTEXT = 512
BATCH = 16


def chronos_forecaster(directory):
    from chronos import Chronos2Pipeline

    model = Chronos2Pipeline.from_pretrained(
        str(directory), device_map="cpu", local_files_only=True, dtype=torch.float32
    )

    def predict(context):
        # The middle dimension is a single variable. Each article is independent.
        quantiles, _ = model.predict_quantiles(
            inputs=context[:, None, :], prediction_length=HORIZON, batch_size=BATCH,
            predict_batches_jointly=False, quantile_levels=[0.1, 0.5, 0.9],
        )
        return torch.cat(quantiles, dim=0).cpu().numpy()

    return predict


def timesfm_forecaster(directory):
    import timesfm

    model = timesfm.TimesFM_2p5_200M_torch(torch_compile=False)
    model.load_checkpoint(str(directory))
    model.compile(timesfm.ForecastConfig(
        max_context=CONTEXT, max_horizon=128, per_core_batch_size=BATCH,
        normalize_inputs=True, use_continuous_quantile_head=True,
        force_flip_invariance=True, infer_is_positive=True, fix_quantile_crossing=True,
    ))

    def predict(context):
        _, quantiles = model.forecast(horizon=HORIZON, inputs=list(context))
        # TimesFM returns a point estimate followed by deciles 1 through 9.
        return quantiles[:, :, [1, 5, 9]]

    return predict


def score(actual, forecasts):
    low, median, high = forecasts.transpose(2, 0, 1)
    result = metrics(actual, median)
    result["coverage_80"] = float(np.mean((low <= actual) & (actual <= high)))
    result["mean_width_80"] = float(np.mean(high - low))
    return result


@torch.inference_mode()
def benchmark(name, cache, dates, values):
    repo, revision, expected = CHECKPOINTS[name]
    directory = cache / repo
    if digest(directory / "model.safetensors") != expected:
        raise ValueError(f"Unexpected weights for {name}")
    print(f"Loading {name} at {revision}", flush=True)
    predict = chronos_forecaster(directory) if name == "Chronos-2" else timesfm_forecaster(directory)
    predictions = []
    for origin in range(len(values) - 2 * BLOCK, len(values), HORIZON):
        context = values[origin - CONTEXT:origin].T.astype(np.float32, order="C")
        q = predict(context)
        if q.shape != (len(PAGES), HORIZON, 3) or not np.isfinite(q).all():
            raise ValueError(f"Invalid predictions for {name} at {dates[origin]}")
        if np.any(np.diff(q, axis=-1) < 0):
            raise ValueError(f"Crossed quantiles for {name} at {dates[origin]}")
        predictions.append(np.maximum(q.transpose(1, 0, 2), 0))
        print(name, dates[origin], flush=True)
    return np.vstack(predictions).astype(float)


def main(cache):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    dates, history = data("history")
    test_dates, test = data("test")
    dates.extend(test_dates)
    values = np.vstack([history, test])
    forecasts = {name: benchmark(name, cache, dates, values) for name in CHECKPOINTS}
    report = {"context_days": CONTEXT, "horizon": HORIZON}
    for stage, span in [("validation", slice(-2 * BLOCK, -BLOCK)), ("test", slice(-BLOCK, None))]:
        actual = values[span]
        report[stage] = {}
        columns = {}
        for name, predictions in forecasts.items():
            prediction = np.round(predictions[span], 4)
            result = score(actual, prediction)
            report[stage][name] = result
            for i, label in enumerate(["p10", "p50", "p90"]):
                columns[f"{name} {label}"] = prediction[:, :, i]
            print(stage, name, *(round(result[k], 5) for k in
                  ["smape", "mae", "rmse", "coverage_80", "mean_width_80"]))
        save_forecasts(f"foundation-{stage}", dates[span], actual, columns)
    (RESULTS / "foundation.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    main(parser.parse_args().cache.resolve())
