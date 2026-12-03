"""Statistical metrics generation using Pandas and NumPy."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from data_automation.cleaning import CleaningAudit
from data_automation.config import AnalyticsConfig


def _safe_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    f = float(val)
    if np.isnan(f) or np.isinf(f):
        return None
    return round(f, 6)


def _is_id_like(col_name: str) -> bool:
    lowered = col_name.lower()
    return lowered == "id" or lowered.endswith("_id")


@dataclass
class AnalyticsReport:
    """Structured statistical analytics output for a cleaned dataset."""

    dataset_name: str
    overview: dict[str, Any]
    numeric_summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    categorical_summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    correlation_matrix: dict[str, dict[str, float | None]] = field(default_factory=dict)
    top_correlations: list[dict[str, Any]] = field(default_factory=list)
    group_aggregations: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    time_series_trends: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_numeric_summary(
    df: pd.DataFrame,
    percentiles: list[float],
) -> dict[str, dict[str, Any]]:
    """Compute descriptive and distribution statistics for numeric columns."""
    summary: dict[str, dict[str, Any]] = {}
    numeric_cols = [
        str(col)
        for col in df.columns
        if pd.api.types.is_numeric_dtype(df[col])
        and not pd.api.types.is_bool_dtype(df[col])
        and not _is_id_like(str(col))
    ]

    for col in numeric_cols:
        series = df[col].dropna().astype(float)
        if series.empty:
            continue

        arr = series.to_numpy()
        mean_val = float(np.mean(arr))
        std_val = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
        q25, q75 = np.percentile(arr, [25, 75])
        pct_values = {f"p{int(round(p * 100))}": _safe_float(np.percentile(arr, p * 100)) for p in percentiles}

        summary[col] = {
            "count": int(len(arr)),
            "sum": _safe_float(np.sum(arr)),
            "mean": _safe_float(mean_val),
            "std": _safe_float(std_val),
            "min": _safe_float(np.min(arr)),
            "max": _safe_float(np.max(arr)),
            "median": _safe_float(np.median(arr)),
            "iqr": _safe_float(q75 - q25),
            "skewness": _safe_float(series.skew()) if len(arr) > 2 else 0.0,
            "kurtosis": _safe_float(series.kurtosis()) if len(arr) > 3 else 0.0,
            "cv": _safe_float(std_val / abs(mean_val)) if mean_val != 0 else None,
            "zero_count": int(np.sum(arr == 0)),
            "negative_count": int(np.sum(arr < 0)),
            "percentiles": pct_values,
        }
    return summary


def compute_categorical_summary(
    df: pd.DataFrame,
    top_n: int = 10,
) -> dict[str, dict[str, Any]]:
    """Compute cardinality and top category frequencies for categorical/text columns."""
    summary: dict[str, dict[str, Any]] = {}
    cat_cols = [
        str(col)
        for col in df.columns
        if (
            pd.api.types.is_object_dtype(df[col])
            or pd.api.types.is_string_dtype(df[col])
            or isinstance(df[col].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(df[col])
        )
        and not _is_id_like(str(col))
    ]

    for col in cat_cols:
        non_null = df[col].dropna()
        if non_null.empty:
            continue
        counts = non_null.value_counts()
        total = int(len(non_null))
        top_items = [
            {
                "value": str(idx),
                "count": int(cnt),
                "pct": round((int(cnt) / total) * 100.0, 2),
            }
            for idx, cnt in counts.head(top_n).items()
        ]
        summary[col] = {
            "count": total,
            "unique_count": int(non_null.nunique()),
            "top_value": str(counts.index[0]),
            "top_frequency": int(counts.iloc[0]),
            "top_categories": top_items,
        }
    return summary


def compute_correlations(
    df: pd.DataFrame,
    numeric_cols: list[str],
) -> tuple[dict[str, dict[str, float | None]], list[dict[str, Any]]]:
    """Compute Pearson correlation matrix and top correlated feature pairs."""
    if len(numeric_cols) < 2:
        return {}, []

    valid_cols = [c for c in numeric_cols if df[c].nunique(dropna=True) > 1]
    if len(valid_cols) < 2:
        return {}, []

    corr_df = df[valid_cols].corr(method="pearson")
    matrix: dict[str, dict[str, float | None]] = {}
    for row_col in corr_df.index:
        matrix[str(row_col)] = {
            str(col): _safe_float(corr_df.loc[row_col, col]) for col in corr_df.columns
        }

    pairs: list[dict[str, Any]] = []
    cols_list = list(corr_df.columns)
    for i in range(len(cols_list)):
        for j in range(i + 1, len(cols_list)):
            c1, c2 = str(cols_list[i]), str(cols_list[j])
            val = _safe_float(corr_df.iloc[i, j])
            if val is not None:
                pairs.append({"feature_a": c1, "feature_b": c2, "correlation": val})

    pairs.sort(key=lambda item: abs(item["correlation"]), reverse=True)
    return matrix, pairs[:10]


def compute_group_aggregations(
    df: pd.DataFrame,
    group_cols: list[str],
    metric_cols: list[str],
    top_n: int = 10,
) -> dict[str, list[dict[str, Any]]]:
    """Aggregate key numeric metrics by configured or low-cardinality categorical columns."""
    if not metric_cols:
        return {}

    target_metrics = metric_cols[:4]
    candidate_groups = [c for c in group_cols if c in df.columns]

    if not candidate_groups:
        candidate_groups = [
            str(col)
            for col in df.columns
            if (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]))
            and not _is_id_like(str(col))
            and 1 < df[col].nunique(dropna=True) <= 25
        ][:3]

    results: dict[str, list[dict[str, Any]]] = {}
    for grp in candidate_groups:
        agg_spec = {m: ["sum", "mean", "median"] for m in target_metrics if m in df.columns}
        if not agg_spec:
            continue
        grouped = df.groupby(grp, dropna=False).agg(agg_spec)
        counts = df.groupby(grp, dropna=False).size().rename("record_count")
        grouped.columns = [f"{col}_{stat}" for col, stat in grouped.columns]
        merged = grouped.join(counts).reset_index()

        sort_col = f"{target_metrics[0]}_sum"
        if sort_col in merged.columns:
            merged = merged.sort_values(by=sort_col, ascending=False)

        records: list[dict[str, Any]] = []
        for _, row in merged.head(top_n).iterrows():
            record: dict[str, Any] = {
                grp: str(row[grp]),
                "record_count": int(row["record_count"]),
            }
            for col in merged.columns:
                if col in {grp, "record_count"}:
                    continue
                record[col] = _safe_float(row[col])
            records.append(record)
        results[grp] = records

    return results


def compute_time_series_trends(
    df: pd.DataFrame,
    date_column: str | None,
    metric_cols: list[str],
    freq: str = "W",
) -> dict[str, Any]:
    """Resample dataset over time to capture volume and primary metric trends."""
    chosen_date_col = date_column if (date_column and date_column in df.columns) else None
    if chosen_date_col is None:
        for col in df.columns:
            if pd.api.types.is_datetime64_any_dtype(df[col]):
                chosen_date_col = str(col)
                break

    if chosen_date_col is None or not pd.api.types.is_datetime64_any_dtype(df[chosen_date_col]):
        return {}

    valid = df.dropna(subset=[chosen_date_col]).copy()
    if valid.empty:
        return {}

    valid = valid.set_index(chosen_date_col).sort_index()
    primary_metric = metric_cols[0] if metric_cols else None

    # Normalize legacy pandas frequency alias 'M' -> 'ME' on pandas 2.2+
    effective_freq = "ME" if freq == "M" else freq
    try:
        period_counts = valid.resample(effective_freq).size()
    except ValueError:
        effective_freq = "W"
        period_counts = valid.resample(effective_freq).size()

    if primary_metric and primary_metric in valid.columns:
        metric_sum = valid[primary_metric].resample(effective_freq).sum()
        metric_mean = valid[primary_metric].resample(effective_freq).mean()
    else:
        metric_sum = None
        metric_mean = None

    periods: list[dict[str, Any]] = []
    for idx, count_val in period_counts.items():
        entry: dict[str, Any] = {
            "period": idx.strftime("%Y-%m-%d"),
            "record_count": int(count_val),
        }
        if metric_sum is not None and metric_mean is not None:
            entry[f"{primary_metric}_sum"] = _safe_float(metric_sum.loc[idx])
            entry[f"{primary_metric}_mean"] = _safe_float(metric_mean.loc[idx])
        periods.append(entry)

    growth_pct: float | None = None
    if primary_metric and len(periods) >= 2:
        first_val = periods[0].get(f"{primary_metric}_sum")
        last_val = periods[-1].get(f"{primary_metric}_sum")
        if first_val not in (None, 0) and last_val is not None:
            growth_pct = round(((last_val - first_val) / abs(first_val)) * 100.0, 2)

    return {
        "date_column": chosen_date_col,
        "frequency": effective_freq,
        "primary_metric": primary_metric,
        "period_count": len(periods),
        "first_to_last_growth_pct": growth_pct,
        "periods": periods,
    }


def analyze_dataset(
    dataset_name: str,
    df: pd.DataFrame,
    config: AnalyticsConfig,
    audit: CleaningAudit | None = None,
) -> AnalyticsReport:
    """Run full statistical analytics suite on a cleaned DataFrame."""
    numeric_summary = compute_numeric_summary(df, percentiles=config.percentiles)
    categorical_summary = compute_categorical_summary(df, top_n=config.top_n_categories)

    metric_cols = [c for c in config.metric_columns if c in numeric_summary]
    if not metric_cols:
        metric_cols = list(numeric_summary.keys())

    corr_matrix, top_corrs = compute_correlations(df, list(numeric_summary.keys()))
    group_aggs = compute_group_aggregations(
        df,
        group_cols=config.group_by_columns,
        metric_cols=metric_cols,
        top_n=config.top_n_categories,
    )
    trends = compute_time_series_trends(
        df,
        date_column=config.date_column,
        metric_cols=metric_cols,
        freq=config.time_freq,
    )

    overview: dict[str, Any] = {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "numeric_column_count": len(numeric_summary),
        "categorical_column_count": len(categorical_summary),
        "datetime_column_count": int(
            sum(1 for col in df.columns if pd.api.types.is_datetime64_any_dtype(df[col]))
        ),
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
        "total_missing_cells": int(df.isna().sum().sum()),
    }
    if audit is not None:
        overview["cleaning_audit"] = audit.to_dict()

    return AnalyticsReport(
        dataset_name=dataset_name,
        overview=overview,
        numeric_summary=numeric_summary,
        categorical_summary=categorical_summary,
        correlation_matrix=corr_matrix,
        top_correlations=top_corrs,
        group_aggregations=group_aggs,
        time_series_trends=trends,
    )
