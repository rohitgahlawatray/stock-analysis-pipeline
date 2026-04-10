"""
Feature engineering for next-day price direction prediction.
"""

import logging

import numpy as np
import pandas as pd

from config import (
    ATR_PERIOD,
    BB_PERIOD,
    BB_STD,
    MODEL_FEATURES,
    RSI_PERIOD,
    SMA_LONG,
    SMA_SHORT,
    TARGET_COL,
    VOL_PERIOD,
    VOLUME_SMA_WIN,
)

logger = logging.getLogger(__name__)


def compute_features(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Compute a leakage-free feature matrix from raw OHLCV data.

    Parameters
    ----------
    df_raw : pd.DataFrame
        Input DataFrame with columns:
        Open, High, Low, Close, Volume

    Returns
    -------
    pd.DataFrame
        Feature DataFrame containing MODEL_FEATURES, close_ref, and target.
    """
    required_cols = {"Open", "High", "Low", "Close", "Volume"}
    missing = required_cols - set(df_raw.columns)
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")

    features_df = df_raw.copy().sort_index()

    close = features_df["Close"]
    high = features_df["High"]
    low = features_df["Low"]
    volume = features_df["Volume"]

    # 1. Returns
    features_df["log_return"] = np.log(close / close.shift(1))
    features_df["return_1d"] = close.pct_change(1)

    # 2. Simple moving averages
    features_df["sma_20"] = close.rolling(
        window=SMA_SHORT,
        min_periods=SMA_SHORT,
    ).mean()

    features_df["sma_50"] = close.rolling(
        window=SMA_LONG,
        min_periods=SMA_LONG,
    ).mean()

    # 3. RSI (Wilder smoothing)
    delta = close.diff(1)
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.ewm(
        alpha=1 / RSI_PERIOD,
        min_periods=RSI_PERIOD,
        adjust=False,
    ).mean()

    avg_loss = loss.ewm(
        alpha=1 / RSI_PERIOD,
        min_periods=RSI_PERIOD,
        adjust=False,
    ).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    features_df["rsi"] = 100 - (100 / (1 + rs))

    # 4. Bollinger Bands
    bb_mid = close.rolling(
        window=BB_PERIOD,
        min_periods=BB_PERIOD,
    ).mean()

    bb_std = close.rolling(
        window=BB_PERIOD,
        min_periods=BB_PERIOD,
    ).std(ddof=1)

    features_df["bb_mid"] = bb_mid
    features_df["bb_upper"] = bb_mid + BB_STD * bb_std
    features_df["bb_lower"] = bb_mid - BB_STD * bb_std
    features_df["bb_width"] = (
        (features_df["bb_upper"] - features_df["bb_lower"])
        / features_df["bb_mid"].replace(0, np.nan)
    )
    features_df["bb_position"] = (
        (close - features_df["bb_lower"])
        / (features_df["bb_upper"] - features_df["bb_lower"]).replace(0, np.nan)
    )

    # 5. Rolling volatility
    features_df["rolling_vol"] = (
        np.sqrt(252)
        * features_df["log_return"]
        .rolling(window=VOL_PERIOD, min_periods=VOL_PERIOD)
        .std()
    )

    # 6. ATR (Wilder smoothing)
    prev_close = close.shift(1)
    high_low = high - low
    high_close = (high - prev_close).abs()
    low_close = (low - prev_close).abs()

    tr = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)

    features_df["atr"] = tr.ewm(
        alpha=1 / ATR_PERIOD,
        min_periods=ATR_PERIOD,
        adjust=False,
    ).mean()

    # 7. Volume features
    features_df["volume_sma"] = volume.rolling(
        window=VOLUME_SMA_WIN,
        min_periods=VOLUME_SMA_WIN,
    ).mean()

    features_df["volume_ratio"] = (
        volume / features_df["volume_sma"].replace(0, np.nan)
    )

    # 8. Target and reference column
    features_df[TARGET_COL] = (close.shift(-1) > close).astype("Int64")
    features_df["close_ref"] = close

    # Warn about warm-up NaNs that will be dropped
    for col in MODEL_FEATURES:
        if features_df[col].isna().any():
            logger.warning("Found NaN in %s, will drop affected rows", col)

    # Drop raw OHLCV columns before returning
    features_df = features_df.drop(
        columns=["Open", "High", "Low", "Close", "Volume"]
    )

    # Drop warm-up rows and final row with unknown target
    features_df = features_df.dropna(subset=MODEL_FEATURES)
    features_df = features_df.dropna(subset=[TARGET_COL])

    # Convert target to regular int after NaN rows removed
    features_df[TARGET_COL] = features_df[TARGET_COL].astype(int)

    return features_df
