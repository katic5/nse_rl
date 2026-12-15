"""Historical data ingestion pipeline for NSE Nifty 500 and benchmark indices."""

from __future__ import annotations

import argparse
import io
import logging
import time
from datetime import date, timedelta
from typing import Any

import pandas as pd
import requests
import yfinance as yf

from .bhavcopy import NSE_HEADERS, NSEBhavcopyFetcher, sync_latest_bhavcopy
from .storage import (
    INDEX_DEFINITIONS,
    MarketDataStore,
    _clean_ohlcv_df,
    _normalize_yfinance_frame,
    get_store,
    normalize_symbol,
)

logger = logging.getLogger(__name__)

NIFTY500_CSV_URLS: tuple[str, ...] = (
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://www.niftyindices.com/IndexConstituent/ind_nifty500list.csv",
)

NSE_INDEX_HISTORY_NAMES: dict[str, str] = {
    "NIFTY 50": "NIFTY 50",
    "NIFTY BANK": "NIFTY BANK",
    "NIFTY SMLCAP 50": "NIFTY SMALLCAP 50",
    "NIFTY MIDCAP 50": "NIFTY MIDCAP 50",
}


def fetch_nifty500_constituents(timeout: float = 20.0) -> list[dict[str, str]]:
    """Download and parse the official NSE Nifty 500 constituent list CSV."""
    last_error: Exception | None = None
    for url in NIFTY500_CSV_URLS:
        try:
            resp = requests.get(url, headers=NSE_HEADERS, timeout=timeout)
            if resp.status_code != 200 or not resp.content:
                continue
            df = pd.read_csv(io.BytesIO(resp.content))
            df.columns = [str(c).strip() for c in df.columns]
            if "Symbol" not in df.columns:
                continue

            constituents: list[dict[str, str]] = []
            seen: set[str] = set()
            for row in df.to_dict(orient="records"):
                raw_sym = str(row.get("Symbol", "")).strip()
                if not raw_sym or raw_sym.upper().startswith("DUMMY"):
                    continue
                canonical = normalize_symbol(raw_sym)
                if canonical in seen:
                    continue
                seen.add(canonical)
                industry = str(row.get("Industry", "Other")).strip() or "Other"
                name = str(row.get("Company Name", canonical)).strip() or canonical
                isin = str(row.get("ISIN Code", "")).strip()
                constituents.append(
                    {
                        "symbol": canonical,
                        "name": name,
                        "sector": industry,
                        "industry": industry,
                        "asset_type": "stock",
                        "isin": isin,
                        "yf_ticker": f"{canonical}.NS",
                    }
                )
            if len(constituents) >= 450:
                return constituents
        except (requests.RequestException, ValueError, KeyError) as exc:
            last_error = exc
            logger.warning("Failed fetching Nifty 500 CSV from %s: %s", url, exc)

    raise RuntimeError(f"Could not download official Nifty 500 constituent list: {last_error}")


def _extract_batch_frames(
    raw: pd.DataFrame | None,
    ticker_to_symbol: dict[str, str],
) -> dict[str, pd.DataFrame]:
    """Extract per-symbol canonical OHLCV DataFrames from a batched yfinance download."""
    result: dict[str, pd.DataFrame] = {}
    if raw is None or raw.empty:
        return result

    if isinstance(raw.columns, pd.MultiIndex):
        level0 = set(raw.columns.get_level_values(0))
        for ticker, sym in ticker_to_symbol.items():
            if ticker not in level0:
                continue
            try:
                sub = raw[ticker]
            except KeyError:
                continue
            cleaned = _normalize_yfinance_frame(sub)
            if not cleaned.empty:
                result[sym] = cleaned
    elif len(ticker_to_symbol) == 1:
        sym = next(iter(ticker_to_symbol.values()))
        cleaned = _normalize_yfinance_frame(raw)
        if not cleaned.empty:
            result[sym] = cleaned

    return result


def _batch_download_yfinance(
    symbol_ticker_pairs: list[tuple[str, str]],
    period: str,
    interval: str,
    batch_size: int = 50,
    pause_seconds: float = 0.25,
) -> dict[str, pd.DataFrame]:
    """Download OHLCV in batches via yfinance and normalize each symbol."""
    collected: dict[str, pd.DataFrame] = {}
    total = len(symbol_ticker_pairs)
    for start in range(0, total, batch_size):
        chunk = symbol_ticker_pairs[start : start + batch_size]
        ticker_map = {ticker: sym for sym, ticker in chunk}
        tickers = list(ticker_map.keys())
        try:
            raw = yf.download(
                tickers=tickers,
                period=period,
                interval=interval,
                group_by="ticker",
                auto_adjust=False,
                progress=False,
                threads=True,
            )
            extracted = _extract_batch_frames(raw, ticker_map)
            collected.update(extracted)
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            logger.warning("Batch download failed (%s %s, offset %d): %s", period, interval, start, exc)

        if pause_seconds > 0 and (start + batch_size) < total:
            time.sleep(pause_seconds)
    return collected


def ingest_all(
    store: MarketDataStore | None = None,
    daily_period: str = "2y",
    hourly_period: str = "60d",
    hourly_stock_limit: int | None = None,
    batch_size: int = 50,
) -> dict[str, Any]:
    """Populate the full Nifty 500 + benchmark indices database (1D, 1W, 1H + Bhavcopy)."""
    t0 = time.perf_counter()
    target_store = store or get_store()

    logger.info("Fetching official NSE Nifty 500 constituent list...")
    stocks = fetch_nifty500_constituents()
    universe_records = [*INDEX_DEFINITIONS, *stocks]
    target_store.save_universe_symbols(universe_records)
    logger.info("Saved %d universe symbols (%d indices, %d stocks).", len(universe_records), len(INDEX_DEFINITIONS), len(stocks))

    # 1. Fetch 1D history for benchmark indices
    daily_data: dict[str, pd.DataFrame] = {}
    fetcher = NSEBhavcopyFetcher(timeout=20.0)
    today = date.today()
    two_years_ago = today - timedelta(days=730)

    for idx_def in INDEX_DEFINITIONS:
        sym = idx_def["symbol"]
        yf_ticker = idx_def["yf_ticker"]
        df_idx = pd.DataFrame()
        if sym == "NIFTY SMLCAP 50":
            # Yahoo Finance only returns 1 daily bar for NIFTYSMLCAP50.NS; use NSE historicalOR API
            df_idx = _clean_ohlcv_df(
                fetcher.fetch_nse_index_history("NIFTY SMALLCAP 50", two_years_ago, today)
            )
        if len(df_idx) < 200:
            try:
                raw = yf.download(
                    yf_ticker,
                    period=daily_period,
                    interval="1d",
                    auto_adjust=False,
                    progress=False,
                    threads=False,
                )
                yf_df = _normalize_yfinance_frame(raw)
                if len(yf_df) > len(df_idx):
                    df_idx = yf_df
            except (OSError, ValueError, RuntimeError, KeyError) as exc:
                logger.warning("yfinance 1D download failed for index %s: %s", sym, exc)

        if len(df_idx) < 200 and sym in NSE_INDEX_HISTORY_NAMES:
            nse_df = _clean_ohlcv_df(
                fetcher.fetch_nse_index_history(NSE_INDEX_HISTORY_NAMES[sym], two_years_ago, today)
            )
            if len(nse_df) > len(df_idx):
                df_idx = nse_df

        if not df_idx.empty:
            daily_data[sym] = df_idx
            logger.info("Index 1D %-16s: %d bars", sym, len(df_idx))

    # 2. Fetch 1D history for all Nifty 500 stocks in batches
    stock_pairs = [(item["symbol"], item["yf_ticker"]) for item in stocks]
    logger.info("Downloading 1D (%s) history for %d Nifty 500 stocks...", daily_period, len(stock_pairs))
    stock_daily = _batch_download_yfinance(
        stock_pairs,
        period=daily_period,
        interval="1d",
        batch_size=batch_size,
    )

    # Retry any missing stocks individually once (including .BO fallback for NSE REITs)
    missing_daily = [(sym, ticker) for sym, ticker in stock_pairs if sym not in stock_daily]
    if missing_daily:
        logger.info("Retrying %d missing 1D stocks individually...", len(missing_daily))
        stock_by_sym = {item["symbol"]: item for item in stocks}
        ticker_updated = False
        for sym, ticker in missing_daily:
            candidates = [ticker, f"{sym}.BO"]
            for cand in candidates:
                try:
                    raw = yf.download(
                        cand,
                        period=daily_period,
                        interval="1d",
                        auto_adjust=False,
                        progress=False,
                        threads=False,
                    )
                    cleaned = _normalize_yfinance_frame(raw)
                    if not cleaned.empty:
                        stock_daily[sym] = cleaned
                        if cand != ticker and sym in stock_by_sym:
                            stock_by_sym[sym]["yf_ticker"] = cand
                            ticker_updated = True
                        break
                except (OSError, ValueError, RuntimeError, KeyError):
                    continue
        if ticker_updated:
            target_store.save_universe_symbols([*INDEX_DEFINITIONS, *stocks])

    daily_data.update(stock_daily)
    daily_stats = target_store.save_daily_dataset(daily_data)
    logger.info("Saved 1D Parquet: %s", daily_stats)

    # 3. Overlay latest official NSE CM Bhavcopy + NSE indices snapshot
    bhav_result = sync_latest_bhavcopy(store=target_store, max_lookback_days=7)
    logger.info("Bhavcopy sync: %s", bhav_result)

    # 4. Pre-cache 1H bars for all benchmark indices + Nifty 500 stocks
    hourly_pairs = [(idx["symbol"], idx["yf_ticker"]) for idx in INDEX_DEFINITIONS]
    hourly_stock_pairs = stock_pairs[:hourly_stock_limit] if hourly_stock_limit is not None else stock_pairs
    hourly_pairs.extend(hourly_stock_pairs)
    logger.info("Downloading 1H (%s) history for %d symbols...", hourly_period, len(hourly_pairs))
    hourly_data = _batch_download_yfinance(
        hourly_pairs,
        period=hourly_period,
        interval="60m",
        batch_size=batch_size,
    )
    hourly_stats = target_store.save_hourly_dataset(hourly_data)
    logger.info("Saved 1H Parquet: %s", hourly_stats)

    elapsed = round(time.perf_counter() - t0, 2)
    health = target_store.get_health_summary()
    return {
        "elapsed_seconds": elapsed,
        "daily": daily_stats,
        "hourly": hourly_stats,
        "bhavcopy": bhav_result,
        "health": health,
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    parser = argparse.ArgumentParser(description="Ingest NSE Nifty 500 + benchmark index market data.")
    parser.add_argument("--daily-period", default="2y", help="yfinance period for 1D bars (default: 2y)")
    parser.add_argument("--hourly-period", default="60d", help="yfinance period for 1H bars (default: 60d)")
    parser.add_argument(
        "--hourly-stock-limit",
        type=int,
        default=None,
        help="Optional cap on number of stocks pre-cached for 1H (default: all Nifty 500)",
    )
    parser.add_argument("--batch-size", type=int, default=50, help="yfinance batch size (default: 50)")
    args = parser.parse_args()

    summary = ingest_all(
        daily_period=args.daily_period,
        hourly_period=args.hourly_period,
        hourly_stock_limit=args.hourly_stock_limit,
        batch_size=args.batch_size,
    )
    logger.info("Ingestion complete: %s", summary)


if __name__ == "__main__":
    main()
