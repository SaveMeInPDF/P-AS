"""Causal stock features and preprocessing shared by short training and serving."""
import numpy as np
import pandas as pd


CONTEXT_COLUMNS = ("ret_5d", "ret_20d", "range_pct", "vol_20", "drawdown_252", "volume_z20")


def short_context(prices, events):
    features = prices.set_index(["ticker", "date"])[list(CONTEXT_COLUMNS)]
    keys = pd.MultiIndex.from_frame(events[["ticker", "as_of_date"]])
    return features.reindex(keys).apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def fit_short_scaler(context):
    """Fit median imputation and standardization on the training dates only."""
    medians = context.median().fillna(0)
    filled = context.fillna(medians)
    scales = filled.std(ddof=0).replace(0, 1)
    return {"median": medians.tolist(), "mean": filled.mean().tolist(), "scale": scales.tolist()}


def short_inputs(windows, context, scaler):
    """Use percentage log returns and the exported scaler for the context inputs."""
    median, mean, scale = (np.asarray(scaler[key], dtype=float) for key in ("median", "mean", "scale"))
    if not all(values.shape == (len(CONTEXT_COLUMNS),) and np.isfinite(values).all()
               for values in (median, mean, scale)) or (scale <= 0).any():
        raise ValueError("Invalid short feature scaler")
    values = context.to_numpy(dtype=float)
    imputed = np.where(np.isfinite(values), values, median)
    standardized = ((imputed - mean) / scale).clip(-10, 10)
    returns = (100 * np.diff(np.log(windows), axis=1)).clip(-30, 30)
    return np.column_stack((returns, standardized)).astype(np.float32)
