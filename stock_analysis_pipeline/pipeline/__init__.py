"""
Pipeline package initialization.

This module makes the pipeline package importable and exposes
the main components for external use.
"""

from .fetch_price import fetch_price_data
from .features import compute_features
from .sentiment import get_daily_sentiment
from .build_dataset import build_dataset, validate_dataset

__all__ = [
    "fetch_price_data",
    "compute_features",
    "get_daily_sentiment",
    "build_dataset",
    "validate_dataset",
]
