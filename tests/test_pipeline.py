"""Tests for source parsing, retry behavior, and CSV-backed pipeline integration."""

import pandas as pd
import pytest

from pipeline.retry import RetryExhausted, call_with_retry
from pipeline.storage import CsvStore
from pipeline.sources import fred_macro, yfinance_news, yfinance_prices

RETRY = {"attempts": 3, "base_delay_sec": 1, "rate_limit_delay_sec": 30}


def test_retry_succeeds_after_failures():
    calls, delays = {"n": 0}, []

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise TimeoutError("timeout")
        return "ok"

    result, attempts = call_with_retry(flaky, RETRY, sleep=delays.append)
    assert (result, attempts, delays) == ("ok", 3, [1, 2])


def test_retry_rate_limit_waits_longer_and_exhausts():
    delays = []
    with pytest.raises(RetryExhausted) as e:
        call_with_retry(lambda: (_ for _ in ()).throw(RuntimeError("Too Many Requests")),
                        RETRY, sleep=delays.append)
    assert delays == [30, 30] and e.value.attempts == 3


def test_prices_normalize_multiindex_and_tz():
    idx = pd.DatetimeIndex(["2026-01-02", "2026-01-05"], tz="America/New_York", name="Date")
    cols = pd.MultiIndex.from_product([["Open", "High", "Low", "Close", "Adj Close", "Volume"], ["AAPL"]])
    raw = pd.DataFrame([[1, 2, 0.5, 1.5, 1.4, 100], [1.5, 2, 1, 1.8, 1.7, 120]], index=idx, columns=cols)
    df = yfinance_prices.normalize(raw, "AAPL")
    assert list(df.columns) == yfinance_prices.COLUMNS
    assert str(df["date"].iloc[0]) == "2026-01-02" and df["volume"].iloc[1] == 120


def test_prices_normalize_empty():
    assert yfinance_prices.normalize(pd.DataFrame(), "X").empty


def test_news_parse_skips_items_without_link():
    items = [{"id": "1", "content": {"title": "A", "pubDate": "2026-09-25T13:55:20Z",
                                     "canonicalUrl": {"url": "http://x/1"}, "provider": {"displayName": "P"}}},
             {"id": "2", "content": {"title": "no link"}}]
    df = yfinance_news.parse(items, "AAPL")
    assert len(df) == 1 and df["publisher"].iloc[0] == "P"


def test_fred_parse_drops_missing_values():
    df = fred_macro.parse("observation_date,VIXCLS\n2026-01-02,15.2\n2026-01-03,.\n", "VIXCLS")
    assert len(df) == 1 and df["value"].iloc[0] == 15.2


def test_csv_upsert_updates_prices_but_keeps_existing_news(tmp_path):
    store = CsvStore(tmp_path)
    store.initialize()
    price = {"ticker": "AAPL", "date": "2026-01-02", "open": 1, "high": 2, "low": 1,
             "close": 1.5, "adj_close": 1.4, "volume": 10, "_load_id": "first",
             "_loaded_at": "2026-01-03"}
    store.upsert("raw.prices", pd.DataFrame([price]), ("ticker", "date"))
    changed_price = {**price, "close": 1.6, "_load_id": "second"}
    store.upsert("raw.prices", pd.DataFrame([changed_price]), ("ticker", "date"))
    assert len(store.read_table("raw.prices")) == 1
    assert float(store.read_table("raw.prices").iloc[0]["close"]) == 1.6

    news = {"ticker": "AAPL", "link": "https://example.test/1", "news_id": "1",
            "pub_date": "2026-01-02", "title": "Original", "content": "", "publisher": "",
            "_load_id": "first", "_loaded_at": "2026-01-03"}
    store.upsert("raw.news", pd.DataFrame([news]), ("ticker", "link"), update=False)
    changed_news = {**news, "title": "Updated"}
    store.upsert("raw.news", pd.DataFrame([changed_news]), ("ticker", "link"), update=False)
    saved_news = store.read_table("raw.news")
    assert len(saved_news) == 1 and saved_news.iloc[0]["title"] == "Original"


def _fake_prices(entity, start, end, cfg):
    days = pd.bdate_range("2026-01-01", periods=60)
    df = pd.DataFrame({"ticker": entity, "date": [d.date() for d in days],
                       "open": 10.0, "high": 11.0, "low": 9.0, "close": 10.0,
                       "adj_close": [10.0 + i * 0.1 for i in range(60)], "volume": 1000})
    df["volume"] = df["volume"].astype("Int64")
    return df


def test_incremental_and_idempotent(monkeypatch, tmp_path):
    from pipeline import load
    from pipeline.config import load_config
    from pipeline.transform import load_reference, run_transform

    cfg = load_config()
    cfg["sources"]["yfinance_news"]["enabled"] = False
    cfg["sources"]["fred_macro"]["enabled"] = False
    cfg["load"]["pause_between_requests_sec"] = 0
    monkeypatch.setitem(load.SPECS, "yfinance_prices",
                        load.SPECS["yfinance_prices"].__class__(**{**load.SPECS["yfinance_prices"].__dict__,
                                                                   "fetch": _fake_prices}))
    store = CsvStore(tmp_path)
    store.initialize()
    tickers = load_reference(store, cfg)[:2]

    load.run_load(store, cfg, tickers, sources=["yfinance_prices"], sleep=lambda s: None)
    n1 = len(store.read_table("raw.prices"))
    load.run_load(store, cfg, tickers, sources=["yfinance_prices"], sleep=lambda s: None)
    n2 = len(store.read_table("raw.prices"))
    assert n1 == n2 == 120

    run_transform(store, cfg)
    assert len(store.read_table("mart.mart_drawdown_monitor")) == 2
    fact = store.read_table("mart.fact_price_daily")
    assert len(fact) == 120
    assert pd.isna(pd.to_numeric(fact.iloc[0]["ret_5d"], errors="coerce"))
    assert float(fact.iloc[5]["ret_5d"]) == pytest.approx(0.05)
    assert not store.read_table("meta.load_log")["status"].eq("failed").any()


def test_transform_handles_missing_values_in_price_csv(tmp_path):
    from pipeline.config import load_config
    from pipeline.transform import run_transform

    cfg = load_config()
    store = CsvStore(tmp_path)
    store.initialize()
    prices = _fake_prices("AAPL", None, None, cfg)
    prices.loc[0, ["close", "adj_close"]] = None
    prices.loc[1, "volume"] = None
    store.write_table("raw.prices", prices)

    run_transform(store, cfg)

    rejected = store.read_table("stg.prices_rejected")
    assert rejected["reason"].tolist() == ["null_price"]
    fact = store.read_table("mart.fact_price_daily", dtype=str)
    assert len(fact) == len(prices) - 1
    assert fact["volume"].iloc[0] == ""
    assert float(fact["ret_1d"].iloc[1]) == pytest.approx(10.2 / 10.1 - 1)
