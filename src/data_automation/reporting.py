"""Export cleaned datasets, JSON metrics, and Markdown analytical reports."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from data_automation.analytics import AnalyticsReport
from data_automation.cleaning import CleaningAudit
from data_automation.config import OutputConfig
from data_automation.visualization import ChartArtifact


@dataclass
class DatasetExportArtifacts:
    """Paths produced when exporting a single processed dataset."""

    cleaned_files: dict[str, Path]
    metrics_json_path: Path | None
    markdown_report_path: Path | None
    chart_paths: list[Path]


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (np.isnan(val) or np.isinf(val)) else val
    if isinstance(obj, (np.ndarray,)):
        return obj.tolist()
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def export_cleaned_dataset(
    df: pd.DataFrame,
    dataset_name: str,
    dataset_dir: Path,
    formats: list[str],
) -> dict[str, Path]:
    """Write cleaned DataFrame to requested file formats (csv, xlsx, json)."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    exported: dict[str, Path] = {}

    for raw_fmt in formats:
        fmt = raw_fmt.lower()
        if fmt == "csv":
            out_path = dataset_dir / f"{dataset_name}_cleaned.csv"
            df.to_csv(out_path, index=False, encoding="utf-8")
            exported["csv"] = out_path
        elif fmt == "xlsx":
            out_path = dataset_dir / f"{dataset_name}_cleaned.xlsx"
            excel_df = df.copy()
            for col in excel_df.columns:
                if isinstance(excel_df[col].dtype, pd.DatetimeTZDtype):
                    excel_df[col] = excel_df[col].dt.tz_localize(None)
            excel_df.to_excel(out_path, index=False, engine="openpyxl")
            exported["xlsx"] = out_path
        elif fmt == "json":
            out_path = dataset_dir / f"{dataset_name}_cleaned.json"
            df.to_json(out_path, orient="records", indent=2, date_format="iso")
            exported["json"] = out_path

    return exported


def build_markdown_report(
    report: AnalyticsReport,
    audit: CleaningAudit,
    charts: list[ChartArtifact],
    dataset_dir: Path,
) -> str:
    """Render a concise executive Markdown summary report."""
    lines: list[str] = [
        f"# Automated Data Analysis Report: `{report.dataset_name}`",
        "",
        "## 1. Dataset Overview & Cleaning Audit",
        "",
        f"- **Rows (Before -> After):** {audit.rows_before} -> {audit.rows_after}",
        f"- **Columns (Before -> After):** {audit.columns_before} -> {audit.columns_after}",
        f"- **Duplicates Removed:** {audit.duplicates_removed}",
        f"- **Outlier Policy:** `{audit.outlier_method}` (`{audit.outlier_action}`)",
        f"- **Remaining Missing Cells:** {report.overview['total_missing_cells']}",
        "",
    ]

    if audit.imputed_counts:
        lines.extend(
            [
                "### Missing Data Imputation Summary",
                "",
                "| Column | Missing Before | Imputed Count | Strategy |",
                "| --- | ---: | ---: | --- |",
            ]
        )
        for col, cnt in audit.imputed_counts.items():
            before_cnt = audit.missing_before.get(col, cnt)
            strategy = audit.imputation_strategies_used.get(col, "-")
            lines.append(f"| `{col}` | {before_cnt} | {cnt} | `{strategy}` |")
        lines.append("")

    if audit.outliers_detected:
        lines.extend(
            [
                "### Outlier Handling Summary",
                "",
                "| Column | Outliers Detected | Action |",
                "| --- | ---: | --- |",
            ]
        )
        for col, cnt in audit.outliers_detected.items():
            lines.append(f"| `{col}` | {cnt} | `{audit.outlier_action}` |")
        lines.append("")

    if report.numeric_summary:
        lines.extend(
            [
                "## 2. Numeric Statistical Metrics",
                "",
                "| Feature | Count | Mean | Std | Min | Median | Max | Skewness |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for col, stats in report.numeric_summary.items():
            lines.append(
                f"| `{col}` | {stats['count']} | {stats['mean']} | {stats['std']} | "
                f"{stats['min']} | {stats['median']} | {stats['max']} | {stats['skewness']} |"
            )
        lines.append("")

    if report.categorical_summary:
        lines.extend(
            [
                "## 3. Categorical Breakdown",
                "",
                "| Feature | Non-Null | Unique | Top Value | Top Frequency |",
                "| --- | ---: | ---: | --- | ---: |",
            ]
        )
        for col, stats in report.categorical_summary.items():
            lines.append(
                f"| `{col}` | {stats['count']} | {stats['unique_count']} | "
                f"`{stats['top_value']}` | {stats['top_frequency']} |"
            )
        lines.append("")

    if report.top_correlations:
        lines.extend(
            [
                "## 4. Top Feature Correlations (Pearson r)",
                "",
                "| Feature A | Feature B | Correlation |",
                "| --- | --- | ---: |",
            ]
        )
        for item in report.top_correlations[:6]:
            lines.append(
                f"| `{item['feature_a']}` | `{item['feature_b']}` | {item['correlation']} |"
            )
        lines.append("")

    if report.time_series_trends and report.time_series_trends.get("periods"):
        ts = report.time_series_trends
        lines.extend(
            [
                "## 5. Time-Series Trend Summary",
                "",
                f"- **Date Column:** `{ts.get('date_column')}`",
                f"- **Resample Frequency:** `{ts.get('frequency')}` ({ts.get('period_count')} periods)",
                f"- **Primary Metric:** `{ts.get('primary_metric')}`",
                f"- **First-to-Last Period Change:** {ts.get('first_to_last_growth_pct')}%",
                "",
            ]
        )

    if charts:
        lines.extend(["## 6. Exploratory Visual Charts", ""])
        for chart in charts:
            rel_path = chart.path.relative_to(dataset_dir).as_posix()
            lines.append(f"### {chart.title}")
            lines.append(chart.description)
            lines.append("")
            lines.append(f"![{chart.title}]({rel_path})")
            lines.append("")

    return "\n".join(lines)


def write_dataset_outputs(
    df_cleaned: pd.DataFrame,
    report: AnalyticsReport,
    audit: CleaningAudit,
    charts: list[ChartArtifact],
    dataset_dir: Path,
    output_config: OutputConfig,
) -> DatasetExportArtifacts:
    """Persist cleaned dataset files, JSON metrics, and Markdown report."""
    cleaned_files = export_cleaned_dataset(
        df=df_cleaned,
        dataset_name=report.dataset_name,
        dataset_dir=dataset_dir,
        formats=output_config.export_cleaned_formats,
    )

    metrics_path: Path | None = None
    if output_config.generate_json_metrics:
        metrics_path = dataset_dir / "metrics.json"
        metrics_path.write_text(
            json.dumps(report.to_dict(), indent=2, default=_json_default),
            encoding="utf-8",
        )

    report_path: Path | None = None
    if output_config.generate_markdown_report:
        report_path = dataset_dir / "summary_report.md"
        md_content = build_markdown_report(report, audit, charts, dataset_dir)
        report_path.write_text(md_content, encoding="utf-8")

    return DatasetExportArtifacts(
        cleaned_files=cleaned_files,
        metrics_json_path=metrics_path,
        markdown_report_path=report_path,
        chart_paths=[c.path for c in charts],
    )
