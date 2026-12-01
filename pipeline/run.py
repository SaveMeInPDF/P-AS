"""Точка входа: python -m pipeline run [--stage load|transform|all] ; python -m pipeline status"""
import argparse
import logging
import sys

from forecast.service import refresh_forecast
from forecast.short_service import refresh_short_forecast

from .config import load_config, resolve
from .load import SPECS, run_load
from .storage import CsvStore
from .transform import load_reference, run_transform


logger = logging.getLogger(__name__)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pipeline")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="загрузка и/или преобразование")
    r.add_argument("--stage", choices=["load", "transform", "all"], default="all")
    r.add_argument("--sources", nargs="*", choices=list(SPECS), help="ограничить набор источников")
    r.add_argument("--full-refresh", action="store_true", help="игнорировать водяной знак (upsert безопасен)")
    sub.add_parser("status", help="последние записи журнала загрузок")
    forecast = sub.add_parser("forecast", help="пересчитать голоса по готовой витрине цен")
    forecast.add_argument("--short", action="store_true", help="прогноз снижения для анализа шорта")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    store = CsvStore(resolve(cfg, cfg["storage"]["directory"]))
    store.initialize()

    if args.cmd == "forecast":
        refresh = refresh_short_forecast if args.short else refresh_forecast
        print(refresh(store, cfg, require_bundle=True))
        return 0

    if args.cmd == "status":
        log = store.read_table("meta.load_log")
        columns = ["run_id", "source", "entity", "status", "rows_fetched", "rows_inserted",
                   "attempts", "started_at", "error_message"]
        log = log.sort_values("started_at", ascending=False).head(30)[columns]
        log = log.rename(columns={"error_message": "error"})
        log["error"] = log["error"].astype(str).str[:60]
        print(log.to_string(index=False))
        return 0

    logging.basicConfig(format="%(message)s")
    logging.getLogger("pipeline").setLevel(logging.INFO)
    logger.info("run: reading company reference")
    tickers = load_reference(store, cfg)
    exit_code = 0
    if args.stage in ("load", "all"):
        s = run_load(store, cfg, tickers, args.sources, args.full_refresh)
        print(f"load: {s}", flush=True)
        if s["failed"] and not (s["success"] or s["no_new_data"]):
            exit_code = 1                                   # не загружено ничего — сигнал оркестратору
    if args.stage in ("transform", "all"):
        logger.info("transform: rebuilding staging and marts")
        run_transform(store, cfg)
        print("transform: staging and marts rebuilt", flush=True)
        logger.info("forecast: calculating model votes")
        print(refresh_forecast(store, cfg), flush=True)
        if "short_forecast" in cfg:
            logger.info("short forecast: calculating model votes")
            print(refresh_short_forecast(store, cfg), flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
