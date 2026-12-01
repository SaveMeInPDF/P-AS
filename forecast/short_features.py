"""Short-forecast labels and inputs built from completed daily stock bars."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import price_windows


@dataclass(frozen=True)
class ShortTarget:
    horizon_sessions: int = 5
    min_drop: float = 0.01

    def __post_init__(self):
        if type(self.horizon_sessions) is not int or self.horizon_sessions < 1:
            raise ValueError("short_forecast.horizon_sessions must be a positive integer")
        if not 0 < self.min_drop < 1:
            raise ValueError("short_forecast.min_drop must be between 0 and 1")


def target_from_config(cfg):
    options = cfg.get("short_forecast", {})
    return ShortTarget(options.get("horizon_sessions", 5), float(options.get("min_drop", 0.01)))


def closed_stock_prices(store, *, utc_day=None):
    """Use a conservative prior-UTC-day cutoff across all tracked exchanges."""
    if utc_day is None:
        utc_day = pd.Timestamp.now(tz="UTC").date()
    companies = store.read_table("mart.dim_company", dtype=str)
    tickers = companies.loc[companies["instrument_type"].eq("stock"), "ticker"]
    prices = store.read_table("mart.fact_price_daily", dtype=str)
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    return prices.loc[prices["ticker"].isin(tickers) & prices["date"].lt(pd.Timestamp(utc_day))]


def short_windows(prices, target: ShortTarget):
    """At close t, label a hypothetical short entered at open t+1 and exited at close t+H."""
    data = prices[["ticker", "date", "open", "close", "adj_close"]].copy()
    data["date"] = pd.to_datetime(data["date"], errors="coerce")
    data = data.dropna(subset=["ticker", "date"]).sort_values(["ticker", "date"])
    for column in ("open", "close", "adj_close"):
        data[column] = pd.to_numeric(data[column], errors="coerce")

    events, windows = price_windows(data)
    data["adjusted_open"] = data["open"] * data["adj_close"].div(data["close"].where(data["close"].gt(0)))
    ticker = data.groupby("ticker", sort=False)
    data["entry_date"] = ticker["date"].shift(-1)
    data["entry_price"] = ticker["adjusted_open"].shift(-1)
    data["exit_date"] = ticker["date"].shift(-target.horizon_sessions)
    data["exit_price"] = ticker["adj_close"].shift(-target.horizon_sessions)
    labels = data.rename(columns={"date": "as_of_date"})
    events = events.drop(columns=["target_date", "target"]).merge(
        labels[["ticker", "as_of_date", "entry_date", "entry_price", "exit_date", "exit_price"]],
        on=["ticker", "as_of_date"], validate="one_to_one", sort=False,
    )
    entry, exit_ = events["entry_price"], events["exit_price"]
    good = entry.gt(0) & exit_.gt(0) & np.isfinite(entry) & np.isfinite(exit_)
    events = events.loc[good].copy()
    events["gross_short_return"] = 1 - events["exit_price"] / events["entry_price"]
    events["target_date"] = events["exit_date"]
    events["target"] = events["exit_price"].le(events["entry_price"] * (1 - target.min_drop)).astype(int)
    return events.reset_index(drop=True), windows[good.to_numpy()]
