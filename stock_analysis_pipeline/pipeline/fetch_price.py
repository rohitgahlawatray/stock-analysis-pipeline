"""
Price data fetching module.

This module handles downloading OHLCV data from Yahoo Finance,
cleaning it, and preparing it for feature engineering.

All data leakage rules are respected:
- Only data up to and including each day is used
- No forward-looking information is introduced
"""

import logging
from datetime import datetime

import pandas as pd
import yfinance as yf

from config import (
    TICKER,
    START_DATE,
    END_DATE,
    RAW_DIR,
)

logger = logging.getLogger(__name__)


def fetch_price_data() -> pd.DataFrame:
    """
    Fetch daily OHLCV price data from Yahoo Finance.

    Downloads and cleans price data for the configured ticker.
    Handles MultiIndex columns from yfinance safely.
    Validates and cleans the data according to leakage rules.

    Returns:
        pd.DataFrame: Cleaned DataFrame with DatetimeIndex named 'date',
                      containing Open, High, Low, Close, Volume columns.
                      Sorted ascending, no duplicates, no NaN in Close.

    Raises:
        ValueError: If required columns are missing after download.
        Exception: If data fetch fails.
    """
    logger.info(f"Fetching price data for {TICKER} from {START_DATE} to {END_DATE}")

    # Download data with auto-adjusted prices
    ticker = yf.Ticker(TICKER)
    hist = ticker.history(start=START_DATE, end=END_DATE)

    if hist.empty:
        raise ValueError(f"No data retrieved for {TICKER} in the specified range.")

    # Handle MultiIndex columns if present (yfinance sometimes adds 'Adj Close')
    if isinstance(hist.columns, pd.MultiIndex):
        # Flatten MultiIndex columns
        hist.columns = hist.columns.get_level_values(-1)
        logger.info("Flattened MultiIndex columns from yfinance.")

    # Normalize column names
    required_columns = ["Open", "High", "Low", "Close", "Volume"]
    available_columns = list(hist.columns)

    # Check for required columns
    missing = set(required_columns) - set(available_columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Set DatetimeIndex and rename to 'date'
    hist.index = pd.to_datetime(hist.index)
    hist.index.name = "date"

    # Sort ascending and drop duplicates
    hist = hist.sort_index()
    hist = hist[~hist.index.duplicated(keep="first")]

    # Drop rows where Close is NaN or <= 0
    hist = hist[hist["Close"].notna() & (hist["Close"] > 0)]

    # Ensure all required columns exist after filtering
    for col in required_columns:
        if col not in hist.columns:
            raise ValueError(f"Required column '{col}' missing after filtering.")

    # Save to raw directory
    raw_path = RAW_DIR / f"{TICKER}_raw.csv"
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    hist.to_csv(raw_path)
    logger.info(f"Saved raw data to {raw_path}")

    logger.info(f"Fetched {len(hist)} trading days for {TICKER}")
    return hist
