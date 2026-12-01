"""Identical, ticker-local price windows for training and live forecasts."""
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


LOOKBACK = 20  # daily returns, computed from 21 adjusted closes
DEGREE = 2
NEURAL = ("lstm", "cnn", "mlp", "neural_boost")
VOTERS = (*NEURAL, "polynomial")


def price_windows(prices: pd.DataFrame, *, latest: bool = False):
    """Return aligned metadata and price windows. Only training rows use a future close."""
    data = prices[["ticker", "date", "adj_close"]].copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data["adj_close"] = pd.to_numeric(data["adj_close"], errors="coerce")
    data = data.dropna(subset=["ticker", "date"]).sort_values(["ticker", "date"])
    if data.duplicated(["ticker", "date"]).any():
        raise ValueError("Duplicate ticker/date in the daily price mart")

    frames, windows = [], []
    length = LOOKBACK + 1
    for ticker, rows in data.groupby("ticker", sort=False):
        closes = rows["adj_close"].to_numpy(dtype=float)
        width = length if latest else length + 1
        if len(closes) < width:
            continue
        if latest:
            samples = closes[-width:][None, :]
            dates = rows["date"].to_numpy()[-1:]
        else:
            samples = sliding_window_view(closes, width)
            dates = rows["date"].to_numpy()[length - 1:-1]
        valid = np.isfinite(samples).all(axis=1) & (samples > 0).all(axis=1)
        if not valid.any():
            continue
        samples = samples[valid]
        frame = pd.DataFrame({"ticker": ticker, "as_of_date": dates[valid]})
        if not latest:
            frame["target_date"] = rows["date"].to_numpy()[length:][valid]
            frame["target"] = (samples[:, -1] > samples[:, -2]).astype(int)
        frames.append(frame)
        windows.append(samples[:, :length])
    if not frames:
        columns = ["ticker", "as_of_date"] if latest else ["ticker", "as_of_date", "target_date", "target"]
        return pd.DataFrame(columns=columns), np.empty((0, length))
    return pd.concat(frames, ignore_index=True), np.concatenate(windows)


def daily_returns(windows):
    """Keep the original fractional log-return scale for version-one weights."""
    return np.diff(np.log(windows), axis=1).clip(-30, 30).astype(np.float32)


def polynomial_change(windows, horizon_sessions=1):
    """Extrapolate a quadratic relative to the most recent close."""
    x = np.arange(-LOOKBACK, 1, dtype=float) / LOOKBACK
    # Center at the last close so a completely flat window extrapolates to exactly zero.
    relative = windows / windows[:, -1:] - 1
    coefficients = np.polynomial.polynomial.polyfit(x, relative.T, DEGREE)
    return np.polynomial.polynomial.polyval(horizon_sessions / LOOKBACK, coefficients)


def polynomial_vote(windows):
    return polynomial_change(windows) > 0
