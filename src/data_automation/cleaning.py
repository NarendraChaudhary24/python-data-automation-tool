"""Automated data cleaning, missing value imputation, and outlier handling."""

from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from data_automation.config import CleaningConfig


@dataclass
class CleaningAudit:
    """Detailed audit trail of transformations applied during cleaning."""

    rows_before: int
    rows_after: int
    columns_before: int
    columns_after: int
    duplicates_removed: int
    whitespace_trimmed_columns: list[str] = field(default_factory=list)
    parsed_date_columns: list[str] = field(default_factory=list)
    missing_before: dict[str, int] = field(default_factory=dict)
    missing_after: dict[str, int] = field(default_factory=dict)
    imputed_counts: dict[str, int] = field(default_factory=dict)
    imputation_strategies_used: dict[str, str] = field(default_factory=dict)
    outliers_detected: dict[str, int] = field(default_factory=dict)
    outlier_method: str = "none"
    outlier_action: str = "clip"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CleaningResult:
    """Cleaned DataFrame paired with its transformation audit."""

    dataframe: pd.DataFrame
    audit: CleaningAudit


def _is_id_column(col_name: str, exclude_list: list[str]) -> bool:
    lowered = col_name.lower()
    exclude_lower = {name.lower() for name in exclude_list}
    return lowered in exclude_lower or lowered.endswith("_id")


def _looks_like_date_column(col_name: str, series: pd.Series) -> bool:
    lowered = col_name.lower()
    if any(token in lowered for token in ("date", "time", "timestamp", "created_at", "updated_at")):
        return pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)
    return False


def _impute_series(series: pd.Series, strategy: str) -> tuple[pd.Series, int]:
    missing_mask = series.isna()
    missing_count = int(missing_mask.sum())
    if missing_count == 0 or strategy == "drop":
        return series, 0

    if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series):
        if strategy == "mean":
            fill_val = series.mean()
            fill_val = 0.0 if pd.isna(fill_val) else float(fill_val)
            return series.fillna(fill_val), missing_count
        if strategy == "median":
            fill_val = series.median()
            fill_val = 0.0 if pd.isna(fill_val) else float(fill_val)
            return series.fillna(fill_val), missing_count
        if strategy == "zero":
            return series.fillna(0), missing_count
        if strategy == "ffill":
            filled = series.ffill().bfill()
            if filled.isna().any():
                filled = filled.fillna(0)
            return filled, missing_count

    if pd.api.types.is_datetime64_any_dtype(series):
        if strategy == "ffill":
            filled = series.ffill().bfill()
            return filled, int(missing_count - filled.isna().sum())
        return series, 0

    # Categorical / string / boolean handling
    if strategy == "mode":
        modes = series.mode(dropna=True)
        fill_val = modes.iloc[0] if not modes.empty else "Unknown"
        return series.fillna(fill_val), missing_count
    if strategy == "unknown":
        return series.fillna("Unknown"), missing_count
    if strategy == "zero":
        return series.fillna(0), missing_count
    if strategy == "ffill":
        filled = series.ffill().bfill()
        if filled.isna().any():
            filled = filled.fillna("Unknown")
        return filled, missing_count

    return series, 0


def _compute_outlier_bounds(
    series: pd.Series,
    method: str,
    threshold: float,
) -> tuple[pd.Series, float | None, float | None]:
    valid = series.dropna()
    if len(valid) < 4:
        return pd.Series(False, index=series.index), None, None

    if method == "iqr":
        q1 = float(np.percentile(valid, 25))
        q3 = float(np.percentile(valid, 75))
        iqr = q3 - q1
        if iqr == 0:
            return pd.Series(False, index=series.index), None, None
        lower = q1 - threshold * iqr
        upper = q3 + threshold * iqr
        mask = (series < lower) | (series > upper)
        return mask.fillna(False), lower, upper

    if method == "zscore":
        mean = float(np.mean(valid))
        std = float(np.std(valid, ddof=0))
        if std == 0:
            return pd.Series(False, index=series.index), None, None
        lower = mean - threshold * std
        upper = mean + threshold * std
        z_scores = (series - mean).abs() / std
        mask = z_scores > threshold
        return mask.fillna(False), lower, upper

    return pd.Series(False, index=series.index), None, None


def clean_dataset(raw_df: pd.DataFrame, config: CleaningConfig) -> CleaningResult:
    """Clean a raw DataFrame according to CleaningConfig and return CleaningResult."""
    df = raw_df.copy()
    rows_before = int(len(df))
    columns_before = int(len(df.columns))

    # Standardize string representation of empty strings to NaN after optional whitespace strip
    trimmed_cols: list[str] = []
    if config.strip_whitespace:
        for col in df.columns:
            if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
                non_null = df[col].dropna()
                if not non_null.empty and non_null.map(lambda v: isinstance(v, str)).any():
                    df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
                    df[col] = df[col].replace({"": np.nan, "NA": np.nan, "N/A": np.nan, "null": np.nan})
                    trimmed_cols.append(str(col))

    # Parse configured or auto-detected date columns
    parsed_date_cols: list[str] = []
    candidate_date_cols = set(config.parse_dates)
    if config.auto_parse_dates:
        for col in df.columns:
            if _looks_like_date_column(str(col), df[col]):
                candidate_date_cols.add(str(col))

    for col in df.columns:
        col_name = str(col)
        if col_name in candidate_date_cols and not pd.api.types.is_datetime64_any_dtype(df[col]):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                parsed = pd.to_datetime(df[col], errors="coerce", format="mixed")
            non_null_orig = int(df[col].notna().sum())
            non_null_parsed = int(parsed.notna().sum())
            if non_null_orig == 0 or (non_null_parsed / max(non_null_orig, 1)) >= 0.6:
                df[col] = parsed
                parsed_date_cols.append(col_name)

    # Deduplicate rows
    duplicates_removed = 0
    if config.drop_duplicates:
        before_dedup = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        duplicates_removed = int(before_dedup - len(df))

    missing_before = {str(col): int(df[col].isna().sum()) for col in df.columns}

    # Drop rows for columns explicitly set to 'drop'
    drop_cols: list[str] = []
    for col in df.columns:
        col_name = str(col)
        if _is_id_column(col_name, config.exclude_id_columns):
            continue
        is_num = pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col])
        default_strategy = config.numeric_imputation if is_num else config.categorical_imputation
        strategy = config.column_imputation.get(col_name, default_strategy)
        if strategy == "drop":
            drop_cols.append(col_name)

    if drop_cols:
        df = df.dropna(subset=drop_cols).reset_index(drop=True)

    # Impute missing values
    imputed_counts: dict[str, int] = {}
    strategies_used: dict[str, str] = {}

    for col in df.columns:
        col_name = str(col)
        if _is_id_column(col_name, config.exclude_id_columns):
            continue
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            strategy = config.column_imputation.get(col_name, "ffill")
        elif pd.api.types.is_numeric_dtype(df[col]) and not pd.api.types.is_bool_dtype(df[col]):
            strategy = config.column_imputation.get(col_name, config.numeric_imputation)
        else:
            strategy = config.column_imputation.get(col_name, config.categorical_imputation)

        filled_series, imputed_n = _impute_series(df[col], strategy)
        df[col] = filled_series
        if imputed_n > 0:
            imputed_counts[col_name] = imputed_n
            strategies_used[col_name] = strategy

    # Outlier detection & handling
    outliers_detected: dict[str, int] = {}
    if config.outlier_method != "none":
        target_cols = (
            config.outlier_columns
            if config.outlier_columns
            else [
                str(col)
                for col in df.columns
                if pd.api.types.is_numeric_dtype(df[col])
                and not pd.api.types.is_bool_dtype(df[col])
                and not _is_id_column(str(col), config.exclude_id_columns)
            ]
        )
        rows_to_keep = pd.Series(True, index=df.index)

        for col_name in target_cols:
            if col_name not in df.columns:
                continue
            mask, lower, upper = _compute_outlier_bounds(
                df[col_name],
                method=config.outlier_method,
                threshold=config.outlier_threshold,
            )
            outlier_count = int(mask.sum())
            if outlier_count == 0:
                continue
            outliers_detected[col_name] = outlier_count

            if config.outlier_action == "clip" and lower is not None and upper is not None:
                clipped = df[col_name].clip(lower=lower, upper=upper)
                if pd.api.types.is_integer_dtype(df[col_name].dtype):
                    df[col_name] = clipped.round().astype(df[col_name].dtype)
                else:
                    df[col_name] = clipped
            elif config.outlier_action == "flag":
                df[f"{col_name}_is_outlier"] = mask
            elif config.outlier_action == "remove":
                rows_to_keep &= ~mask

        if config.outlier_action == "remove":
            df = df.loc[rows_to_keep].reset_index(drop=True)

    missing_after = {str(col): int(df[col].isna().sum()) for col in df.columns}

    audit = CleaningAudit(
        rows_before=rows_before,
        rows_after=int(len(df)),
        columns_before=columns_before,
        columns_after=int(len(df.columns)),
        duplicates_removed=duplicates_removed,
        whitespace_trimmed_columns=trimmed_cols,
        parsed_date_columns=parsed_date_cols,
        missing_before=missing_before,
        missing_after=missing_after,
        imputed_counts=imputed_counts,
        imputation_strategies_used=strategies_used,
        outliers_detected=outliers_detected,
        outlier_method=config.outlier_method,
        outlier_action=config.outlier_action,
    )
    return CleaningResult(dataframe=df, audit=audit)
