"""Out-of-time diagnostics for the short target and its hypothetical trades."""
import numpy as np
import pandas as pd
import torch

from .features import NEURAL, VOTERS
from .short_inputs import fit_short_scaler, short_inputs
from .training import fit_model


def chronological_blocks(events, calibration_start, test_start, test_end=None):
    origin = events["as_of_date"]
    exit_date = events["target_date"]
    train = exit_date.lt(calibration_start)
    calibration = origin.ge(calibration_start) & exit_date.lt(test_start)
    test = origin.ge(test_start)
    if test_end is not None:
        test &= exit_date.lt(test_end)
    return train.to_numpy(), calibration.to_numpy(), test.to_numpy()


def fit_short_models(events, windows, context, train, *, seed=42):
    scaler = fit_short_scaler(context.iloc[train])
    inputs = short_inputs(windows, context, scaler)
    features = torch.from_numpy(inputs[train])
    labels = torch.tensor(events.loc[train, "target"].to_numpy(), dtype=torch.float32)
    models = {name: fit_model(name, features, labels, seed, balance_classes=True) for name in NEURAL}
    return models, scaler, inputs


def choose_short_threshold(scores, candidates, gross_returns, round_trip_cost):
    """Prefer a positive calibration return per opportunity, with abstention as baseline."""
    scores = np.asarray(scores)
    net = np.asarray(gross_returns) - round_trip_cost
    minimum_signals = max(50, int(np.ceil(len(scores) * 0.01)))
    best_threshold = None
    best_total = 0.0
    for candidate in candidates:
        selected = scores >= candidate
        if selected.sum() >= minimum_signals:
            total = net[selected].sum()
            if total > best_total:
                best_threshold, best_total = candidate, total
    return best_threshold


def short_scores(events, votes, round_trip_cost, *, additional_signals=None):
    if not np.isfinite(round_trip_cost) or round_trip_cost < 0:
        raise ValueError("short_forecast.round_trip_cost must be a non-negative fraction")
    actual = events["target"].to_numpy(dtype=bool)
    net = events["gross_short_return"].to_numpy() - round_trip_cost
    predictions = votes[[*VOTERS, "drop_signal"]].astype(bool).assign(always_short=True)
    if additional_signals is not None:
        predictions = predictions.assign(**additional_signals)
    rows = []
    for name in predictions:
        signaled = predictions[name].to_numpy()
        trades = int(signaled.sum())
        correct = int((signaled & actual).sum())
        rows.append({
            "model": name,
            "signals": trades,
            "hits": correct,
            "precision": correct / trades if trades else np.nan,
            "recall": correct / actual.sum() if actual.any() else np.nan,
            "mean_net_return": net[signaled].mean() if trades else np.nan,
            "net_per_opportunity": net[signaled].sum() / len(net),
            "profitable_share": (net[signaled] > 0).mean() if trades else np.nan,
        })
    return pd.DataFrame(rows).set_index("model")
