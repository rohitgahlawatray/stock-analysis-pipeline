"""
Test suite for the stock analysis pipeline.

Tests cover:
1. Temporal integrity (DatetimeIndex, sorted, no duplicates)
2. No leakage (no raw price columns, correct target calculation)
3. Label correctness (binary target, both classes present)
4. Feature completeness (all MODEL_FEATURES present, no NaN)

Run with: python -m pytest tests/test_pipeline.py -v
"""

import os
import tempfile
from pathlib import Path

import pandas as pd
import pytest
import numpy as np

# Add parent directory to path for imports
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    MODEL_FEATURES,
    TARGET_COL,
    MIN_ROWS_REQUIRED,
    REFERENCE_COL,
)

from pipeline.fetch_price import fetch_price_data
from pipeline.features import compute_features
from pipeline.build_dataset import build_dataset, validate_dataset


class TestFetchPrice:
    """Tests for fetch_price.py"""

    def test_fetch_returns_dataframe(self):
        """Test that fetch_price_data returns a DataFrame."""
        df = fetch_price_data()
        assert isinstance(df, pd.DataFrame)

    def test_fetch_has_correct_index(self):
        """Test that index is DatetimeIndex named 'date'."""
        df = fetch_price_data()
        assert isinstance(df.index, pd.DatetimeIndex)
        assert df.index.name == "date"

    def test_fetch_index_sorted(self):
        """Test that index is sorted ascending."""
        df = fetch_price_data()
        assert df.index.is_monotonic_increasing

    def test_fetch_no_duplicate_dates(self):
        """Test that there are no duplicate dates."""
        df = fetch_price_data()
        assert not df.index.duplicated().any()

    def test_fetch_has_required_columns(self):
        """Test that required columns exist."""
        df = fetch_price_data()
        required = ["Open", "High", "Low", "Close", "Volume"]
        for col in required:
            assert col in df.columns

    def test_fetch_close_positive(self):
        """Test that all Close values are positive."""
        df = fetch_price_data()
        assert (df["Close"] > 0).all()


class TestCreateFeatures:
    """Tests for features.py"""

    @pytest.fixture
    def sample_price_data(self):
        """Create sample price data for testing."""
        dates = pd.date_range("2018-01-01", periods=100, freq="B")
        # Create realistic price data with controlled volatility
        # Use a random walk with smaller steps to keep price within Bollinger Bands
        base = 150
        # Use smaller volatility to keep price within reasonable bounds
        close_values = base + np.cumsum(np.random.randn(100) * 0.1)
        # Ensure all close values are positive
        close_values = np.maximum(close_values, 100)
        # Add some realistic daily movements
        close_values = close_values + np.random.choice([-1, 1], size=100) * np.random.uniform(0.5, 2.0, size=100)
        df = pd.DataFrame({
            "Open": close_values + np.random.randn(100) * 0.3,
            "High": close_values + np.abs(np.random.randn(100)) * 0.5,
            "Low": close_values - np.abs(np.random.randn(100)) * 0.5,
            "Close": close_values,
            "Volume": 1000000 + np.arange(100) * 10000,
        }, index=dates)
        return df

    def test_create_features_returns_dataframe(self, sample_price_data):
        """Test that compute_features returns a DataFrame."""
        df = compute_features(sample_price_data)
        assert isinstance(df, pd.DataFrame)

    def test_create_features_has_model_features(self, sample_price_data):
        """Test that all MODEL_FEATURES are present."""
        df = compute_features(sample_price_data)
        for col in MODEL_FEATURES:
            assert col in df.columns

    def test_create_features_has_reference_column(self, sample_price_data):
        """Test that close_ref exists but is not in MODEL_FEATURES."""
        df = compute_features(sample_price_data)
        assert REFERENCE_COL in df.columns
        assert REFERENCE_COL not in MODEL_FEATURES

    def test_create_features_no_raw_columns(self, sample_price_data):
        """Test that raw price columns are removed."""
        df = compute_features(sample_price_data)
        raw_cols = ["Open", "High", "Low", "Close", "Volume"]
        for col in raw_cols:
            assert col not in df.columns

    def test_create_features_target_binary(self, sample_price_data):
        """Test that target is binary {0, 1}."""
        df = compute_features(sample_price_data)
        unique_targets = set(df[TARGET_COL].unique())
        assert unique_targets.issubset({0, 1})

    def test_create_features_no_nan_in_features(self, sample_price_data):
        """Test that no NaN in MODEL_FEATURES."""
        df = compute_features(sample_price_data)
        for col in MODEL_FEATURES:
            assert not df[col].isna().any()

    def test_create_features_no_nan_in_target(self, sample_price_data):
        """Test that no NaN in target."""
        df = compute_features(sample_price_data)
        assert not df[TARGET_COL].isna().any()

    def test_create_features_target_has_both_classes(self, sample_price_data):
        """Test that target has both 0 and 1 classes."""
        df = compute_features(sample_price_data)
        unique_targets = set(df[TARGET_COL].unique())
        assert 0 in unique_targets
        assert 1 in unique_targets

    def test_create_features_rsi_bounded(self, sample_price_data):
        """Test that RSI is bounded in [0, 100]."""
        df = compute_features(sample_price_data)
        rsi_values = df["rsi"].values
        assert (rsi_values >= 0).all()
        assert (rsi_values <= 100).all()

    def test_create_features_bb_position_bounded(self, sample_price_data):
        """Test that bb_position is mostly in [0, 1]."""
        df = compute_features(sample_price_data)
        bb_pos_values = df["bb_position"].values
        # Allow up to 5% outside [0, 1] due to edge cases
        outside_count = ((bb_pos_values < 0) | (bb_pos_values > 1)).sum()
        total = len(bb_pos_values)
        assert outside_count <= 0.05 * total

    def test_create_features_volume_ratio_positive(self, sample_price_data):
        """Test that volume_ratio is strictly positive."""
        df = compute_features(sample_price_data)
        vol_ratio_values = df["volume_ratio"].values
        assert (vol_ratio_values > 0).all()


class TestBuildDataset:
    """Tests for build_dataset.py"""

    def test_build_dataset_returns_dataframe(self):
        """Test that build_dataset returns a DataFrame."""
        df = build_dataset()
        assert isinstance(df, pd.DataFrame)

    def test_build_dataset_has_correct_index(self):
        """Test that index is DatetimeIndex named 'date'."""
        df = build_dataset()
        assert isinstance(df.index, pd.DatetimeIndex)
        assert df.index.name == "date"

    def test_build_dataset_index_sorted(self):
        """Test that index is sorted ascending."""
        df = build_dataset()
        assert df.index.is_monotonic_increasing

    def test_build_dataset_no_duplicate_dates(self):
        """Test that there are no duplicate dates."""
        df = build_dataset()
        assert not df.index.duplicated().any()

    def test_build_dataset_has_model_features(self):
        """Test that all MODEL_FEATURES are present."""
        df = build_dataset()
        for col in MODEL_FEATURES:
            assert col in df.columns

    def test_build_dataset_has_target(self):
        """Test that target column exists."""
        df = build_dataset()
        assert TARGET_COL in df.columns

    def test_build_dataset_target_binary(self):
        """Test that target is binary."""
        df = build_dataset()
        unique_targets = set(df[TARGET_COL].unique())
        assert unique_targets.issubset({0, 1})

    def test_build_dataset_no_nan_in_features(self):
        """Test that no NaN in MODEL_FEATURES."""
        df = build_dataset()
        for col in MODEL_FEATURES:
            assert not df[col].isna().any()

    def test_build_dataset_no_nan_in_target(self):
        """Test that no NaN in target."""
        df = build_dataset()
        assert not df[TARGET_COL].isna().any()

    def test_build_dataset_no_raw_columns(self):
        """Test that raw price columns are not present."""
        df = build_dataset()
        raw_cols = ["Open", "High", "Low", "Close", "Volume"]
        for col in raw_cols:
            assert col not in df.columns

    def test_build_dataset_row_count(self):
        """Test that dataset has at least MIN_ROWS_REQUIRED rows."""
        df = build_dataset()
        assert len(df) >= MIN_ROWS_REQUIRED

    def test_build_dataset_not_empty(self):
        """Test that dataset is not empty."""
        df = build_dataset()
        assert len(df) > 0

    def test_build_dataset_target_class_balance(self):
        """Test that majority class is less than 70%."""
        df = build_dataset()
        target_counts = df[TARGET_COL].value_counts()
        majority_ratio = target_counts.max() / len(df)
        assert majority_ratio < 0.70

    def test_build_dataset_reference_column_exists(self):
        """Test that close_ref exists."""
        df = build_dataset()
        assert REFERENCE_COL in df.columns


class TestValidation:
    """Tests for validate_dataset function."""

    def test_validate_valid_dataset(self):
        """Test validation passes for valid dataset."""
        df = build_dataset()
        assert validate_dataset(df) is True

    def test_validate_invalid_index_type(self):
        """Test validation fails for non-DatetimeIndex."""
        df = build_dataset()
        df.index = range(len(df))
        with pytest.raises(ValueError, match="DatetimeIndex"):
            validate_dataset(df)

    def test_validate_invalid_index_name(self):
        """Test validation fails for wrong index name."""
        df = build_dataset()
        df.index.name = "wrong_name"
        with pytest.raises(ValueError, match="'date'"):
            validate_dataset(df)

    def test_validate_unsorted_index(self):
        """Test validation fails for unsorted index."""
        df = build_dataset()
        df = df.iloc[::-1].copy()
        with pytest.raises(ValueError, match="sorted ascending"):
            validate_dataset(df)

    def test_validate_duplicate_dates(self):
        """Test validation fails for duplicate dates."""
        df = build_dataset()
        # Properly create duplicate dates by concatenating a copy of the first row
        df = pd.concat([df, df.iloc[[0]]])
        # Use case-insensitive regex to match "duplicate" in the error message
        with pytest.raises(ValueError, match="(?i)duplicate"):
            validate_dataset(df)
