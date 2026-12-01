"""Refresh the direction mart from the published bundle and current daily prices."""
import pandas as pd

from pipeline.config import resolve
from .features import VOTERS, price_windows


TABLE = "mart.mart_price_direction"


def bundle_path(cfg):
    return resolve(cfg, cfg.get("forecast", {}).get("bundle", "models/direction.zip"))


def refresh_forecast(store, cfg, *, require_bundle=False):
    path = bundle_path(cfg)
    if not path.is_file():
        if require_bundle:
            raise FileNotFoundError(f"Ensemble not found at {path}. Run notebooks/train_ensemble.ipynb.")
        store.write_table(TABLE, pd.DataFrame())
        return "forecast skipped: train the ensemble in notebooks/train_ensemble.ipynb"

    from .bundle import load_bundle
    from .models import predict

    models, manifest = load_bundle(path)
    prices = store.read_table("mart.fact_price_daily", dtype=str)
    meta, windows = price_windows(prices, latest=True)
    if len(meta):
        votes = predict(models, windows)
        for name in VOTERS:
            votes[name] = votes[name].map({1: "up", 0: "flat_or_down"})
        meta = meta.join(votes)
        meta["trained_through"] = manifest["trained_through"]
    store.write_table(TABLE, meta)
    return f"forecast: {len(meta)} tickers scored out of {prices['ticker'].nunique()}"
