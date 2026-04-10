"""
Sentiment analysis stub module.

This module provides a clean stub for sentiment integration.
Currently disabled (USE_SENTIMENT=False) but ready for future FinBERT implementation.

IMPORTANT:
- Do not fabricate sentiment scores
- Do not implement FinBERT yet
- If USE_SENTIMENT is True, raise NotImplementedError with clear message
"""

import logging
from typing import Optional

import pandas as pd

from config import (
    USE_SENTIMENT,
    SENTIMENT_SIMULATE,
    FINBERT_MODEL,
)

logger = logging.getLogger(__name__)


def get_daily_sentiment(date_index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Get daily sentiment scores for the given date index.

    This is a stub implementation. If USE_SENTIMENT is True,
    raises NotImplementedError with a clear message.

    Args:
        date_index: DatetimeIndex of dates to get sentiment for

    Returns:
        pd.DataFrame: Empty DataFrame indexed by date_index if USE_SENTIMENT is False.
                      Will contain sentiment columns if USE_SENTIMENT is True (not implemented yet).

    Raises:
        NotImplementedError: If USE_SENTIMENT is True (FinBERT not yet implemented)
    """
    if USE_SENTIMENT:
        raise NotImplementedError(
            f"Sentiment analysis is enabled (USE_SENTIMENT=True) but not yet implemented.\n"
            f"FinBERT model: {FINBERT_MODEL}\n"
            f"Please implement the FinBERT integration before enabling sentiment."
        )

    logger.info("Sentiment analysis is disabled (USE_SENTIMENT=False)")
    logger.info("Returning empty DataFrame with date_index as index")

    # Return empty DataFrame with the same index
    # Do not fabricate zeros or fake sentiment scores
    return pd.DataFrame(index=date_index)


def simulate_sentiment(date_index: pd.DatetimeIndex) -> pd.DataFrame:
    """
    Simulate sentiment scores for testing purposes.

    Only used when SENTIMENT_SIMULATE is True and USE_SENTIMENT is False.
    This allows testing the pipeline without actual FinBERT calls.

    Args:
        date_index: DatetimeIndex of dates to simulate sentiment for

    Returns:
        pd.DataFrame: DataFrame with simulated sentiment columns indexed by date_index
    """
    if not SENTIMENT_SIMULATE:
        return get_daily_sentiment(date_index)

    logger.info("Simulating sentiment scores for testing")

    # Create simulated sentiment DataFrame
    sentiment_df = pd.DataFrame(
        {
            "sentiment_score": [0.0] * len(date_index),  # Neutral baseline
            "sentiment_label": ["neutral"] * len(date_index),
        },
        index=date_index,
    )

    return sentiment_df
