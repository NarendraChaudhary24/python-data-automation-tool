"""Tests for statistical analytics and Matplotlib visualizations."""

from pathlib import Path

import pandas as pd

from data_automation.analytics import analyze_dataset
from data_automation.cleaning import clean_dataset
from data_automation.config import AnalyticsConfig, CleaningConfig, VisualizationConfig
from data_automation.visualization import generate_charts


def test_analytics_and_charts(tmp_path: Path) -> None:
    df = pd.DataFrame(
        {
            "order_id": [f"ORD-{i}" for i in range(20)],
            "order_date": pd.date_range("2026-01-01", periods=20, freq="D").astype(str),
            "category": ["Electronics", "Apparel", "Books", "Fitness"] * 5,
            "revenue": [100 + i * 10.0 for i in range(20)],
            "units": [1 + (i % 4) for i in range(20)],
        }
    )
    df.loc[3, "revenue"] = None

    cleaned = clean_dataset(df, CleaningConfig())
    report = analyze_dataset(
        "orders",
        cleaned.dataframe,
        AnalyticsConfig(group_by_columns=["category"], time_freq="W"),
        audit=cleaned.audit,
    )

    assert "revenue" in report.numeric_summary
    assert report.numeric_summary["revenue"]["count"] == 20
    assert "category" in report.categorical_summary
    assert "category" in report.group_aggregations
    assert report.time_series_trends["period_count"] >= 2
    assert "revenue" in report.correlation_matrix

    charts = generate_charts(
        cleaned.dataframe,
        report,
        charts_dir=tmp_path / "charts",
        config=VisualizationConfig(dpi=100),
        audit=cleaned.audit,
    )
    chart_names = {c.path.name for c in charts}
    assert "missing_data_audit.png" in chart_names
    assert "numeric_distributions.png" in chart_names
    assert "correlation_heatmap.png" in chart_names
    assert "categorical_breakdown.png" in chart_names
    assert "time_series_trends.png" in chart_names
    assert all(c.path.exists() and c.path.stat().st_size > 0 for c in charts)
