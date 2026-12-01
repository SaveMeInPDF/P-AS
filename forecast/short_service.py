"""Short-target forecasts backed by a separately trained ensemble bundle."""
import pandas as pd

from pipeline.config import resolve
from .features import polynomial_change, price_windows
from .short_features import closed_stock_prices, target_from_config
from .short_inputs import CONTEXT_COLUMNS, short_context, short_inputs


SHORT_TABLE = "mart.mart_short_forecast"


def short_bundle_path(cfg):
    return resolve(cfg, cfg.get("short_forecast", {}).get("bundle", "models/short_v2.zip"))


def short_contract(target, *, calibrated_cost=None):
    from .bundle import CONTRACT

    contract = {**CONTRACT, "target": "short_from_next_adjusted_open_to_horizon_close",
                "horizon_sessions": target.horizon_sessions, "min_drop": target.min_drop}
    if calibrated_cost is not None:
        contract.update(
            format_version=2, features="pct_log_returns_with_standardized_context",
            context_columns=list(CONTEXT_COLUMNS), round_trip_cost=calibrated_cost,
        )
    return contract


def predict_short(models, windows, target, *, features=None):
    from .models import feature_votes, network_votes

    votes = network_votes(models, windows) if features is None else feature_votes(models, features)
    # The next open is unknown at signal time. Use the latest close as its proxy for this voter.
    votes["polynomial"] = (polynomial_change(windows, target.horizon_sessions) <= -target.min_drop).astype(int)
    votes["drop_votes"] = votes.sum(axis=1)
    votes["drop_signal"] = votes["drop_votes"].ge(3)
    return votes


def screen_flags(scores, threshold):
    return scores.ge(threshold) if threshold is not None else pd.Series(False, index=scores.index)


def refresh_short_forecast(store, cfg, *, require_bundle=False):
    path = short_bundle_path(cfg)
    if not path.is_file():
        message = f"Short ensemble missing at {path}. Run notebooks/train_short_ensemble.ipynb."
        if require_bundle:
            raise FileNotFoundError(message)
        store.write_table(SHORT_TABLE, pd.DataFrame())
        return message

    from .bundle import load_bundle

    target = target_from_config(cfg)
    cost = float(cfg.get("short_forecast", {}).get("round_trip_cost", 0.003))
    models, manifest = load_bundle(
        path, contract=short_contract(target, calibrated_cost=cost), previous_contract=short_contract(target),
    )
    threshold = manifest.get("screen_min_votes")
    if threshold is not None and (type(threshold) is not int or threshold not in (3, 4, 5)):
        raise ValueError(f"Invalid screen_min_votes in {path}")
    prices = closed_stock_prices(store)
    meta, windows = price_windows(prices, latest=True)
    if not meta.empty:
        features = None
        if manifest["format_version"] == 2:
            features = short_inputs(windows, short_context(prices, meta), manifest["context_scaler"])
        meta = meta.join(predict_short(models, windows, target, features=features))
        meta["screen_signal"] = screen_flags(meta["drop_votes"], threshold)
        meta["screen_min_votes"] = threshold
        meta["horizon_sessions"] = target.horizon_sessions
        meta["min_drop"] = target.min_drop
        meta["trained_through"] = manifest["trained_through"]
        meta["calibrated_through"] = manifest.get("calibrated_through", "")
    store.write_table(SHORT_TABLE, meta)
    return f"short forecast: {len(meta)} stocks scored out of {prices['ticker'].nunique()}"
