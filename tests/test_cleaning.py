"""Tests for cleaning, imputation, deduplication, and outlier handling."""

import numpy as np
import pandas as pd

from data_automation.cleaning import clean_dataset
from data_automation.config import CleaningConfig


def test_cleaning_imputes_deduplicates_and_clips_outliers() -> None:
    df = pd.DataFrame(
        {
            "order_id": ["ORD-1", "ORD-2", "ORD-2", "ORD-3", "ORD-4", "ORD-5", "ORD-6"],
            "order_date": [
                "2026-01-01",
                "2026-01-02",
                "2026-01-02",
                "2026-01-03",
                "2026-01-04",
                "2026-01-05",
                "2026-01-06",
            ],
            "region": ["  East ", "West", "West", None, "East", "West", "East"],
            "amount": [100.0, 110.0, 110.0, np.nan, 105.0, 95.0, 9999.0],
            "discount": [5.0, np.nan, np.nan, 10.0, 5.0, 0.0, 5.0],
        }
    )

    cfg = CleaningConfig(
        drop_duplicates=True,
        strip_whitespace=True,
        numeric_imputation="median",
        categorical_imputation="mode",
        column_imputation={"discount": "zero"},
        outlier_method="iqr",
        outlier_action="clip",
        outlier_threshold=1.5,
    )

    result = clean_dataset(df, cfg)
    cleaned = result.dataframe
    audit = result.audit

    assert audit.duplicates_removed == 1
    assert audit.rows_after == 6
    assert cleaned["region"].isna().sum() == 0
    assert cleaned["amount"].isna().sum() == 0
    assert cleaned["discount"].isna().sum() == 0
    assert cleaned.loc[cleaned["order_id"] == "ORD-3", "discount"].iloc[0] == 10.0
    assert cleaned.loc[cleaned["order_id"] == "ORD-2", "discount"].iloc[0] == 0.0
    assert "amount" in audit.outliers_detected
    assert cleaned["amount"].max() < 9999.0
    assert pd.api.types.is_datetime64_any_dtype(cleaned["order_date"])


def test_outlier_flag_and_remove_modes() -> None:
    df = pd.DataFrame(
        {
            "id": [1, 2, 3, 4, 5, 6],
            "val": [10.0, 11.0, 12.0, 10.5, 11.5, 500.0],
        }
    )

    flagged = clean_dataset(
        df,
        CleaningConfig(outlier_method="iqr", outlier_action="flag", outlier_threshold=1.5),
    )
    assert "val_is_outlier" in flagged.dataframe.columns
    assert int(flagged.dataframe["val_is_outlier"].sum()) == 1

    removed = clean_dataset(
        df,
        CleaningConfig(outlier_method="iqr", outlier_action="remove", outlier_threshold=1.5),
    )
    assert len(removed.dataframe) == 5
    assert removed.dataframe["val"].max() < 500.0
