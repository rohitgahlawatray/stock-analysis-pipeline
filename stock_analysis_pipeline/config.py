"""
Configuration module for the stock analysis pipeline.

This module contains all configuration constants, paths, and parameters
used throughout the pipeline. All values are centralized here to ensure
consistency across the codebase.
"""

from pathlib import Path

# =============================================================================
# DATA CONFIGURATION
# =============================================================================

TICKER = "AAPL"
START_DATE = "2018-01-01"
END_DATE = "2024-01-01"

# =============================================================================
# PATH CONFIGURATION
# =============================================================================

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SENTIMENT_DIR = BASE_DIR / "data" / "sentiment"

# =============================================================================
# INDICATOR PARAMETERS
# =============================================================================

SMA_SHORT = 20
SMA_LONG = 50
RSI_PERIOD = 14
BB_PERIOD = 20
BB_STD = 2.0
ATR_PERIOD = 14
VOL_PERIOD = 20
VOLUME_SMA_WIN = 20

# =============================================================================
# MODEL FEATURES
# =============================================================================

# These are the ONLY features allowed in the final model
# Raw Open, High, Low, Close, Volume are explicitly excluded
MODEL_FEATURES = [
    "log_return",
    "return_1d",
    "sma_20",
    "sma_50",
    "rsi",
    "bb_mid",
    "bb_upper",
    "bb_lower",
    "bb_width",
    "bb_position",
    "rolling_vol",
    "atr",
    "volume_sma",
    "volume_ratio",
]

# Reference column for plotting (NOT in MODEL_FEATURES)
REFERENCE_COL = "close_ref"

# =============================================================================
# TARGET CONFIGURATION
# =============================================================================

TARGET_COL = "target"

# =============================================================================
# SENTIMENT CONFIGURATION
# =============================================================================

FINBERT_MODEL = "ProsusAI/finbert"
USE_SENTIMENT = False
SENTIMENT_SIMULATE = True

# =============================================================================
# VALIDATION THRESHOLDS
# =============================================================================

MIN_ROWS_REQUIRED = 200
MAX_LEAKAGE_TOLERANCE = 0.0
