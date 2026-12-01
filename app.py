"""Interactive browser dashboards backed by the CSV marts."""
import pandas as pd
import streamlit as st

from forecast.features import VOTERS
from forecast.service import TABLE
from forecast.short_service import SHORT_TABLE
from pipeline.config import load_config, resolve
from pipeline.storage import CsvStore


st.set_page_config(page_title="Stock drawdown dashboard", layout="wide")


def _read_marts():
    cfg = load_config()
    store = CsvStore(resolve(cfg, cfg["storage"]["directory"]))
    try:
        monitor = store.read_table("mart.mart_drawdown_monitor", dtype=str)
        prices = store.read_table("mart.fact_price_daily", dtype=str)
        news = store.read_table("mart.fact_news", dtype=str)
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Cannot load dashboard CSV data: {exc}")
        st.info("Run `python -m pipeline run --stage transform` to create the mart CSV files.")
        st.stop()

    for frame, columns in (
        (monitor, ["adj_close", "ret_1d", "ret_5d", "ret_20d", "drawdown_252", "vol_20", "vix"]),
        (prices, ["adj_close", "ma_20", "ma_50", "ret_1d"]),
    ):
        for column in columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")

    monitor["as_of_date"] = pd.to_datetime(monitor["as_of_date"], errors="coerce")
    monitor["alert_level"] = monitor["alert_level"].astype(str).str.lower()
    prices["date"] = pd.to_datetime(prices["date"], errors="coerce")
    news["pub_date"] = pd.to_datetime(news["pub_date"], errors="coerce")
    return store, monitor, prices, news


def _show_forecasts(store, filtered):
    st.subheader("Next-session price direction")
    st.caption("Each model votes on whether the next adjusted close will be higher. Three of five votes decide.")
    if not store.path(TABLE).exists():
        st.info("Run the training notebook or use `python -m pipeline forecast` with a trained bundle.")
        return
    forecasts = store.read_table(TABLE, dtype={"ticker": str})
    forecasts["as_of_date"] = pd.to_datetime(forecasts["as_of_date"])
    current = filtered[["ticker", "as_of_date"]].merge(forecasts, on=["ticker", "as_of_date"])
    if current.empty:
        st.info("No current forecasts for this selection. Each ticker needs 21 closes and a trained bundle.")
        return
    current = current.sort_values("ticker")
    for column in (*VOTERS, "direction"):
        current[column] = current[column].map({"up": "Rise", "flat_or_down": "Flat or down"})
    st.dataframe(
        current[["ticker", "as_of_date", "direction", "up_votes", *VOTERS]],
        hide_index=True, width="stretch",
        column_config={
            "ticker": "Ticker", "as_of_date": st.column_config.DateColumn("Last close"),
            "direction": "Majority", "up_votes": "Votes for rise (of 5)", "lstm": "LSTM",
            "cnn": "1D CNN", "mlp": "MLP", "neural_boost": "Neural boosting",
            "polynomial": "Quadratic polynomial",
        },
    )
    st.caption(f"Training data through {current['trained_through'].iloc[0]}.")


def _show_short_forecasts(store, filtered):
    st.subheader("Short forecast")
    if not store.path(SHORT_TABLE).exists():
        st.info("Run the short training notebook or use `python -m pipeline forecast --short` with a trained bundle.")
        return
    try:
        forecasts = store.read_table(SHORT_TABLE, dtype=str)
    except ValueError as exc:
        st.info("Refresh this forecast table with `python -m pipeline forecast --short`.")
        st.caption(str(exc))
        return
    current = forecasts.loc[forecasts["ticker"].isin(filtered["ticker"])].copy()
    if current.empty:
        st.info("No short forecasts for this selection. The model covers stocks with 21 completed daily closes.")
        return
    current["as_of_date"] = pd.to_datetime(current["as_of_date"])
    current["drop_votes"] = pd.to_numeric(current["drop_votes"])
    current = current.sort_values(["drop_votes", "ticker"], ascending=[False, True])
    horizon = int(current["horizon_sessions"].iloc[0])
    min_drop = float(current["min_drop"].iloc[0])
    st.caption(
        f"Target: a drop of at least {min_drop:.1%} from the next session’s open "
        f"to the close of session {horizon}. A majority needs three of five votes."
    )
    screen_min_votes = current["screen_min_votes"].iloc[0]
    calibrated_through = current["calibrated_through"].iloc[0]
    if screen_min_votes:
        st.caption(f"The calibrated screen requires {int(screen_min_votes)} votes.")
    elif calibrated_through:
        st.caption("The calibration period yielded no qualifying vote threshold.")
    else:
        st.caption("Run the current short training notebook to calibrate a screen threshold.")
    current["screen_signal"] = current["screen_signal"].str.lower().map(
        {"true": "Selected", "false": "—"}
    )
    current["drop_signal"] = current["drop_signal"].str.lower().map(
        {"true": "Target drop", "false": "No target drop"}
    )
    for model in VOTERS:
        current[model] = current[model].map({"1": "Target drop", "0": "No target drop"})
    st.dataframe(
        current[["ticker", "as_of_date", "drop_signal", "drop_votes", "screen_signal", *VOTERS]],
        hide_index=True, width="stretch",
        column_config={
            "ticker": "Ticker", "as_of_date": st.column_config.DateColumn("Signal close"),
            "drop_signal": "Majority", "drop_votes": "Votes for drop (of 5)",
            "screen_signal": "Calibrated screen", "lstm": "LSTM",
            "cnn": "1D CNN", "mlp": "MLP", "neural_boost": "Neural boosting",
            "polynomial": "Quadratic polynomial",
        },
    )
    training_date = current["trained_through"].iloc[0]
    calibration_note = f" · Calibration through {calibrated_through}" if calibrated_through else ""
    st.caption(f"Training data through {training_date}{calibration_note}.")


@st.fragment(run_every="60s")
def dashboard():
    store, monitor, prices, news = _read_marts()
    st.caption(f"CSV source: `{store.directory}` · automatically refreshed every 60 seconds")
    if monitor.empty:
        st.warning("The drawdown monitor is empty. Run the pipeline to load and transform data.")
        return

    country_options = ["All"] + sorted(monitor["country"].dropna().astype(str).unique())
    sector_options = ["All"] + sorted(monitor["sector"].dropna().astype(str).unique())
    country_col, sector_col = st.columns(2)
    country = country_col.selectbox("Country", country_options)
    sector = sector_col.selectbox("Sector", sector_options)

    filtered = monitor.copy()
    if country != "All":
        filtered = filtered.loc[filtered["country"].eq(country)]
    if sector != "All":
        filtered = filtered.loc[filtered["sector"].eq(sector)]

    alerts = filtered["alert_level"].isin(["yellow", "red"])
    red_alerts = filtered["alert_level"].eq("red")
    latest = filtered["as_of_date"].max()
    metrics = st.columns(4)
    metrics[0].metric("Companies", len(filtered))
    metrics[1].metric("Alerts", int(alerts.sum()))
    metrics[2].metric("Red alerts", int(red_alerts.sum()))
    metrics[3].metric("Latest data", latest.strftime("%Y-%m-%d") if pd.notna(latest) else "N/A")

    overview_tab, prices_tab, short_tab, forecast_tab, news_tab = st.tabs(
        ["Drawdown monitor", "Price history", "Short forecast", "Forecast", "News"]
    )
    with short_tab:
        _show_short_forecasts(store, filtered)
    with forecast_tab:
        _show_forecasts(store, filtered)
    with overview_tab:
        st.subheader("Latest company status")
        visible = filtered.sort_values(
            "alert_level", key=lambda values: values.map({"red": 0, "yellow": 1, "green": 2}).fillna(3)
        )
        st.dataframe(
            visible[
                ["ticker", "name", "country", "sector", "as_of_date", "adj_close",
                 "ret_1d", "ret_5d", "ret_20d", "drawdown_252", "alert_level"]
            ],
            hide_index=True,
            width="stretch",
            column_config={
                "as_of_date": st.column_config.DateColumn("As of"),
                "adj_close": st.column_config.NumberColumn("Adj. close", format="%.2f"),
                "ret_1d": st.column_config.NumberColumn("1 day", format="percent"),
                "ret_5d": st.column_config.NumberColumn("5 days", format="percent"),
                "ret_20d": st.column_config.NumberColumn("20 days", format="percent"),
                "drawdown_252": st.column_config.NumberColumn("252-day drawdown", format="percent"),
            },
        )

    available_tickers = sorted(filtered["ticker"].dropna().astype(str).unique())
    with prices_tab:
        if not available_tickers:
            st.info("No companies match the selected filters.")
        else:
            ticker = st.selectbox("Ticker", available_tickers, key="price_ticker")
            history = prices.loc[prices["ticker"].eq(ticker)].sort_values("date")
            if history.empty:
                st.info(f"No price history is available for {ticker}.")
            else:
                days = st.selectbox(
                    "History",
                    [90, 180, 365, 1825, 0],
                    format_func=lambda value: "All" if value == 0 else f"Last {value} days",
                    key="history_days",
                )
                if days:
                    history = history.loc[history["date"] >= history["date"].max() - pd.Timedelta(days=days)]
                chart = history.set_index("date")[["adj_close", "ma_20", "ma_50"]].rename(
                    columns={"adj_close": "Adjusted close", "ma_20": "20-day average", "ma_50": "50-day average"}
                )
                st.line_chart(chart)

    with news_tab:
        news_view = news
        if country != "All":
            news_view = news_view.loc[news_view["country"].eq(country)]
        if sector != "All":
            news_view = news_view.loc[news_view["sector"].eq(sector)]
        if available_tickers:
            news_ticker = st.selectbox("Ticker", available_tickers, key="news_ticker")
            news_view = news_view.loc[news_view["ticker"].eq(news_ticker)]
        if news_view.empty:
            st.info("No news matches the selected filters.")
        else:
            news_view = news_view.sort_values("pub_date", ascending=False)
            st.dataframe(
                news_view[["pub_date", "ticker", "title", "publisher", "link"]].head(100),
                hide_index=True,
                width="stretch",
                column_config={
                    "pub_date": st.column_config.DateColumn("Published"),
                    "link": st.column_config.LinkColumn("Article", display_text="Open"),
                },
            )


st.title("Stock drawdown dashboard")
st.write("Explore drawdown alerts, price history, short forecasts, and market news.")
dashboard()
