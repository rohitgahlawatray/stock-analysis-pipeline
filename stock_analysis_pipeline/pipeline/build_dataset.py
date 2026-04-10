"""
Dataset building module.

Orchestrates the full pipeline: fetch -> features -> sentiment -> validate -> save.
Includes comprehensive validation to ensure no data leakage and correct structure.
"""

import logging
import sys
from pathlib import Path

import pandas as pd

# Add parent directory to sys.path for config import
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    TICKER,
    START_DATE,
    END_DATE,
    PROCESSED_DIR,
    MODEL_FEATURES,
    TARGET_COL,
    MIN_ROWS_REQUIRED,
    USE_SENTIMENT,
    SENTIMENT_SIMULATE,
)

from .fetch_price import fetch_price_data
from .features import compute_features
from .sentiment import get_daily_sentiment, simulate_sentiment

logger = logging.getLogger(__name__)


def validate_dataset(df: pd.DataFrame) -> bool:
    """
    Validate the feature DataFrame against all design contract requirements.

    Checks:
    1. Index is DatetimeIndex
    2. Index name is "date"
    3. Index is sorted ascending
    4. No duplicate dates
    5. No NaNs in MODEL_FEATURES
    6. Target column exists
    7. Target is strictly binary {0, 1}
    8. No NaN in target
    9. Raw price columns are not present
    10. At least MIN_ROWS_REQUIRED rows exist

    Args:
        df: DataFrame to validate

    Returns:
        bool: True if all validations pass, False otherwise

    Raises:
        ValueError: If any validation fails with a clear error message
    """
    logger.info("Validating dataset against design contract")

    errors = []

    # 1. Check index is DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        errors.append(f"Index is not DatetimeIndex: {type(df.index)}")

    # 2. Check index name is "date"
    if df.index.name != "date":
        errors.append(f"Index name is not 'date': {df.index.name}")

    # 3. Check index is sorted ascending
    if not df.index.is_monotonic_increasing:
        errors.append("Index is not sorted ascending")

    # 4. Check no duplicate dates
    if df.index.duplicated().any():
        errors.append("Duplicate dates found in index")

    # 5. Check no NaNs in MODEL_FEATURES
    for col in MODEL_FEATURES:
        if col not in df.columns:
            errors.append(f"Missing MODEL_FEATURE: {col}")
        elif df[col].isna().any():
            errors.append(f"NaN found in MODEL_FEATURE: {col}")

    # 6. Check target column exists
    if TARGET_COL not in df.columns:
        errors.append(f"Target column '{TARGET_COL}' not found")

    # 7. Check target is strictly binary {0, 1}
    if TARGET_COL in df.columns:
        unique_targets = set(df[TARGET_COL].unique())
        if not unique_targets.issubset({0, 1}):
            errors.append(f"Target is not binary. Found: {unique_targets}")

    # 8. Check no NaN in target
    if df[TARGET_COL].isna().any():
        errors.append(f"NaN found in target column '{TARGET_COL}'")

    # 9. Check raw price columns are not present
    raw_cols = ["Open", "High", "Low", "Close", "Volume"]
    for col in raw_cols:
        if col in df.columns:
            errors.append(f"Raw price column '{col}' should not be present")

    # 10. Check at least MIN_ROWS_REQUIRED rows exist
    if len(df) < MIN_ROWS_REQUIRED:
        errors.append(f"Dataset has {len(df)} rows, minimum required is {MIN_ROWS_REQUIRED}")

    # Check for close_ref (should exist but not be in MODEL_FEATURES)
    if "close_ref" not in df.columns:
        errors.append("Reference column 'close_ref' not found")

    if errors:
        error_msg = "Dataset validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
        logger.error(error_msg)
        raise ValueError(error_msg)

    logger.info("Dataset validation passed")
    return True


def build_dataset() -> pd.DataFrame:
    """
    Build the complete feature dataset.

    Orchestrates the full pipeline:
    1. Fetch price data from Yahoo Finance
    2. Create technical indicator features
    3. Handle sentiment (disabled by default)
    4. Validate the dataset
    5. Save to PROCESSED_DIR

    Returns:
        pd.DataFrame: Validated feature DataFrame

    Raises:
        ValueError: If validation fails
        Exception: If any step fails
    """
    logger.info("=" * 60)
    logger.info("Starting dataset build pipeline")
    logger.info("=" * 60)

    # Step 1: Fetch price data
    logger.info(f"Step 1/5: Fetching price data for {TICKER}")
    price_df = fetch_price_data()

    # Step 2: Create features
    logger.info(f"Step 2/5: Creating technical indicator features")
    features_df = compute_features(price_df)

    # Step 3: Handle sentiment
    logger.info(f"Step 3/5: Handling sentiment (USE_SENTIMENT={USE_SENTIMENT})")
    if USE_SENTIMENT:
        logger.info("Sentiment is enabled, attempting to fetch sentiment data")
        try:
            sentiment_df = get_daily_sentiment(features_df.index)
            if not sentiment_df.empty:
                # Left-join sentiment onto feature frame
                features_df = features_df.join(sentiment_df, how="left")
                logger.info(f"Joined sentiment data with {len(sentiment_df)} rows")
            else:
                logger.warning("Sentiment DataFrame is empty, skipping merge")
        except NotImplementedError as e:
            logger.warning(f"Sentiment not implemented yet: {e}")
    else:
        logger.info("Sentiment is disabled (USE_SENTIMENT=False)")
        logger.info("Skipping sentiment step")

    # Step 4: Validate dataset
    logger.info(f"Step 4/5: Validating dataset")
    try:
        validate_dataset(features_df)
    except ValueError as e:
        logger.error(f"Validation failed: {e}")
        raise

    # Step 5: Save dataset
    logger.info(f"Step 5/5: Saving dataset to {PROCESSED_DIR}")
    output_path = PROCESSED_DIR / f"{TICKER}_features.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(output_path)
    logger.info(f"Saved {len(features_df)} rows to {output_path}")

    logger.info("=" * 60)
    logger.info("Dataset build completed successfully")
    logger.info("=" * 60)

    return features_df
