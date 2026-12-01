import numpy as np
import pandas as pd
import torch
import yaml

from forecast.bundle import load_bundle, save_bundle
from forecast.features import LOOKBACK, NEURAL, VOTERS, polynomial_vote, price_windows
from forecast.models import build_model, predict
from forecast.service import TABLE
from forecast.training import time_split
from pipeline.config import load_config
from pipeline.run import main
from pipeline.storage import CsvStore


def _prices(ticker, values, start="2025-01-02"):
    return pd.DataFrame({"ticker": ticker, "date": pd.bdate_range(start, periods=len(values)),
                         "adj_close": values})


def test_windows_use_only_one_ticker_and_known_prices():
    a = _prices("AAA", np.arange(30, dtype=float) + 10)
    b = _prices("BBB", np.arange(80, 50, -1))
    both = pd.concat([a, b]).sample(frac=1, random_state=4)
    meta, windows = price_windows(both)
    assert (meta["target"] == meta["ticker"].eq("AAA")).all()
    live, x = price_windows(both[both.date < a.date.iloc[-1]], latest=True)
    for i, row in live.iterrows():
        match = meta.ticker.eq(row.ticker) & meta.as_of_date.eq(row.as_of_date)
        np.testing.assert_array_equal(x[i:i + 1], windows[match])
    train, test = time_split(meta)
    assert meta.target_date[train].max() <= meta.as_of_date[test].min()
    a.loc[a.index[-1], "adj_close"] = np.nan
    latest, _ = price_windows(pd.concat([a, b.iloc[:LOOKBACK]]), latest=True)
    assert latest.empty  # neither an outdated window nor a partial one is scored


def test_quadratic_extrapolation_compares_to_latest_close():
    t = np.linspace(0, 1, LOOKBACK + 1)
    peaks = 100 - (t - 0.6) ** 2  # endpoint above start, next observation lower
    windows = np.stack([100 + t**2, 100 - t**2, peaks, np.ones_like(t)])
    assert polynomial_vote(windows).tolist() == [True, False, False, False]


def test_saved_models_and_majority_through_normal_pipeline(tmp_path, monkeypatch):
    monkeypatch.delenv("PAS_DATA_DIR", raising=False)
    monkeypatch.delenv("PAS_CONFIG", raising=False)
    models = {name: build_model(name) for name in NEURAL}
    with torch.no_grad():
        for model in models.values():
            for parameter in model.parameters():
                parameter.zero_()
        models["lstm"].head.bias.fill_(1)
        models["neural_boost"].initial_logit.fill_(1)
    archive = tmp_path / "weights.zip"
    save_bundle(archive, models, {"trained_through": "2024-12-31"})
    restored, _ = load_bundle(archive)
    check = np.vstack([np.arange(100, 100 + LOOKBACK + 1), np.arange(100, 100 - LOOKBACK - 1, -1)])
    expected = predict(models, check)
    pd.testing.assert_frame_equal(predict(restored, check), expected)
    assert expected.up_votes.tolist() == [3, 2]
    assert expected.direction.tolist() == ["up", "flat_or_down"]

    cfg = load_config()
    cfg.pop("short_forecast", None)
    cfg["storage"]["directory"] = str(tmp_path / "data")
    cfg["forecast"]["bundle"] = str(archive)
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    store = CsvStore(cfg["storage"]["directory"])
    store.initialize()
    quotes = _prices("AAPL", np.arange(100, 130))
    quotes["volume"] = 1000
    for column in ("open", "high", "low", "close"):
        quotes[column] = quotes["adj_close"]
    store.write_table("raw.prices", quotes.iloc[:-1])
    cli = ["--config", str(config_file)]
    assert main(cli + ["run", "--stage", "transform"]) == 0
    first = store.read_table(TABLE)
    assert first.ticker.tolist() == ["AAPL"]
    assert first.as_of_date.iloc[0] == str(quotes.date.iloc[-2].date())
    assert first[list(VOTERS)].eq("up").sum(axis=1).iloc[0] == first.up_votes.iloc[0] == 3
    store.write_table("raw.prices", quotes)
    assert main(cli + ["run", "--stage", "transform"]) == 0
    assert main(cli + ["forecast"]) == 0
    assert store.read_table(TABLE).as_of_date.tolist() == [str(quotes.date.iloc[-1].date())]
