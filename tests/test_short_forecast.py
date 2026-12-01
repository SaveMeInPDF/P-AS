import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from forecast.bundle import load_bundle, save_bundle
from forecast.features import LOOKBACK, NEURAL, VOTERS, price_windows
from forecast.models import build_model
from forecast.short_features import ShortTarget, closed_stock_prices, short_windows
from forecast.short_inputs import CONTEXT_COLUMNS, fit_short_scaler, short_context, short_inputs
from forecast.short_service import SHORT_TABLE, predict_short, short_contract
from forecast.short_training import chronological_blocks, choose_short_threshold, short_scores
from pipeline.config import load_config
from pipeline.run import main
from pipeline.storage import CsvStore


def _quotes(ticker, adjusted, start="2025-01-02"):
    return pd.DataFrame({
        "ticker": ticker, "date": pd.bdate_range(start, periods=len(adjusted)),
        "open": 200, "high": 210, "low": 190, "close": 200,
        "adj_close": adjusted, "volume": 1000,
    })


def test_short_labels_align_next_open_and_fifth_close_across_tickers():
    length = LOOKBACK + 1
    prices = _quotes("AAPL", [100] * (length + 4) + [102])
    prices.loc[length, ["open", "adj_close"]] = [208, 100]
    other = _quotes("MSFT", [60] * (length + 5), start="2025-02-13")
    meta, windows = short_windows(pd.concat([prices, other]).sample(frac=1, random_state=4), ShortTarget())
    assert meta["ticker"].tolist() == ["AAPL", "MSFT"]
    row = meta.iloc[0]
    assert row.as_of_date == prices.date.iloc[length - 1]
    assert row.entry_date == prices.date.iloc[length]
    assert row.target_date == prices.date.iloc[length + 4]
    assert row.entry_price == pytest.approx(104)
    assert row.exit_price == pytest.approx(102)
    assert meta["target"].tolist() == [1, 0]
    assert row.gross_short_return == pytest.approx(1 - 102 / 104)
    known = prices.iloc[:length]
    _, live_windows = price_windows(known, latest=True)
    np.testing.assert_array_equal(windows[:1], live_windows)
    votes = pd.DataFrame({name: [1, 0] for name in (*VOTERS, "drop_signal")})
    stats = short_scores(meta, votes, 0.003)
    assert stats.loc["drop_signal", "precision"] == 1
    assert stats.loc["drop_signal", "mean_net_return"] == pytest.approx(1 - 102 / 104 - 0.003)


def test_short_scaling_alignment_and_calibration():
    dates = pd.to_datetime(["2025-01-02", "2025-02-02", "2025-02-03"])
    quotes = pd.DataFrame({"ticker": ["AAPL"] * 3, "date": dates})
    for column in CONTEXT_COLUMNS:
        quotes[column] = [1.0, 3.0, 1000.0]
    signal_rows = pd.DataFrame({"ticker": ["AAPL"] * 3, "as_of_date": dates[[1, 0, 2]]})
    context = short_context(quotes, signal_rows)
    scaler = fit_short_scaler(context.iloc[:2])
    windows = np.exp(0.01 * np.arange(LOOKBACK + 1))[None, :].repeat(3, axis=0)
    inputs = short_inputs(windows, context, scaler)
    np.testing.assert_allclose(inputs[:, :LOOKBACK], 1)
    np.testing.assert_array_equal(inputs[:, LOOKBACK], [1, -1, 10])

    events = pd.DataFrame({
        "as_of_date": pd.to_datetime(["2022-12-01", "2022-12-29", "2023-02-01",
                                      "2023-12-29", "2024-01-03"]),
        "target_date": pd.to_datetime(["2022-12-08", "2023-01-01", "2023-02-08",
                                      "2024-01-01", "2024-01-10"]),
    })
    train, calibration, test = chronological_blocks(events, pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01"))
    assert train.tolist() == [True, False, False, False, False]
    assert calibration.tolist() == [False, False, True, False, False]
    assert test.tolist() == [False, False, False, False, True]
    votes = np.repeat([3, 4], 60)
    assert choose_short_threshold(votes, (5, 4, 3), np.repeat([-0.02, 0.02], 60), 0.003) == 4
    assert choose_short_threshold(votes, (5, 4, 3), np.zeros(120), 0.003) is None


@pytest.mark.parametrize("extended", [False, True])
def test_short_bundle_and_forecast_cli(tmp_path, monkeypatch, extended):
    monkeypatch.delenv("PAS_DATA_DIR", raising=False)
    monkeypatch.delenv("PAS_CONFIG", raising=False)
    target = ShortTarget()
    context_count = len(CONTEXT_COLUMNS) if extended else 0
    cost = 0.003 if extended else None
    models = {name: build_model(name, context_features=context_count) for name in NEURAL}
    with torch.no_grad():
        for model in models.values():
            for parameter in model.parameters():
                parameter.zero_()
        models["lstm"].head.bias.fill_(1)
        models["neural_boost"].initial_logit.fill_(1)
    archive = tmp_path / "short.zip"
    metadata = {"trained_through": "2024-12-31"}
    if extended:
        metadata.update(
            context_scaler={"median": [0] * context_count, "mean": [0] * context_count, "scale": [1] * context_count},
            calibrated_through="2024-12-31", screen_min_votes=3,
        )
    contract = short_contract(target, calibrated_cost=cost)
    save_bundle(archive, models, metadata, contract=contract)
    with pytest.raises(ValueError, match="Incompatible ensemble"):
        load_bundle(archive, contract=short_contract(ShortTarget(horizon_sessions=10)))
    restored, _ = load_bundle(archive, contract=contract)
    sinking = np.arange(100, 100 - LOOKBACK - 1, -1)[None, :]
    features = np.zeros((1, LOOKBACK + context_count), dtype=np.float32) if extended else None
    assert predict_short(restored, sinking, target, features=features).iloc[0].drop_votes == 3

    cfg = load_config()
    cfg["storage"]["directory"] = str(tmp_path / "data")
    cfg["forecast"]["bundle"] = str(tmp_path / "no-direction.zip")
    cfg["short_forecast"]["bundle"] = str(archive)
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    store = CsvStore(cfg["storage"]["directory"])
    store.initialize()
    prices = _quotes("AAPL", np.arange(110, 80, -1))
    index = _quotes("^GSPC", np.arange(110, 80, -1))
    store.write_table("raw.prices", pd.concat([prices, index]))

    cli = ["--config", str(config_file)]
    assert main(cli + ["run", "--stage", "transform"]) == 0
    row = store.read_table(SHORT_TABLE).iloc[0]
    assert row["ticker"] == "AAPL"
    assert row["as_of_date"] == str(prices["date"].iloc[-1].date())
    assert row["drop_votes"] == 3
    assert row["drop_signal"]
    assert bool(row["screen_signal"]) is extended
    assert main(cli + ["forecast", "--short"]) == 0
    closed = closed_stock_prices(store, utc_day=prices["date"].iloc[-1].date())
    assert closed["ticker"].unique().tolist() == ["AAPL"]
    assert closed["date"].max() == prices["date"].iloc[-2]
