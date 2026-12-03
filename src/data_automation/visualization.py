"""Automated exploratory chart generation using Matplotlib."""

from __future__ import annotations

import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

if "MPLCONFIGDIR" not in os.environ:
    mpl_dir = Path(tempfile.gettempdir()) / "matplotlib"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_automation.analytics import AnalyticsReport
from data_automation.cleaning import CleaningAudit
from data_automation.config import VisualizationConfig

PALETTE = ["#2563EB", "#0D9488", "#D97706", "#DC2626", "#7C3AED", "#0284C7"]


@dataclass
class ChartArtifact:
    """Metadata for a generated Matplotlib PNG chart."""

    title: str
    path: Path
    description: str


def _apply_style(style_name: str) -> None:
    if style_name in plt.style.available:
        plt.style.use(style_name)
    else:
        plt.style.use("default")


def _plot_missing_data_audit(
    audit: CleaningAudit,
    charts_dir: Path,
    dpi: int,
) -> ChartArtifact | None:
    cols = [col for col, cnt in audit.missing_before.items() if cnt > 0]
    if not cols:
        return None

    before_vals = [audit.missing_before[c] for c in cols]
    after_vals = [audit.missing_after.get(c, 0) for c in cols]

    y = np.arange(len(cols))
    height = 0.36

    fig, ax = plt.subplots(figsize=(9, max(3.5, 0.55 * len(cols) + 1.5)))
    ax.barh(y + height / 2, before_vals, height, label="Before Imputation", color="#DC2626", alpha=0.85)
    ax.barh(y - height / 2, after_vals, height, label="After Imputation", color="#0D9488", alpha=0.9)

    ax.set_yticks(y)
    ax.set_yticklabels(cols)
    ax.invert_yaxis()
    ax.set_xlabel("Missing Value Count")
    ax.set_title("Missing Data Audit: Before vs. After Imputation", fontweight="bold", pad=12)
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle="--", alpha=0.4)

    for idx, val in enumerate(before_vals):
        ax.text(val + max(before_vals) * 0.015, idx + height / 2, str(val), va="center", fontsize=8)

    fig.tight_layout()
    out_path = charts_dir / "missing_data_audit.png"
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return ChartArtifact(
        title="Missing Data Audit",
        path=out_path,
        description="Compares missing cell counts per column before and after automated imputation.",
    )


def _plot_numeric_distributions(
    df: pd.DataFrame,
    numeric_cols: list[str],
    charts_dir: Path,
    dpi: int,
) -> ChartArtifact | None:
    if not numeric_cols:
        return None

    n = len(numeric_cols)
    ncols = 2 if n > 1 else 1
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.8 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, col in enumerate(numeric_cols):
        ax = axes_flat[idx]
        data = df[col].dropna().astype(float)
        color = PALETTE[idx % len(PALETTE)]
        ax.hist(data, bins=min(25, max(8, int(np.sqrt(len(data))))), color=color, alpha=0.78, edgecolor="white")
        mean_val = float(data.mean())
        med_val = float(data.median())
        ax.axvline(mean_val, color="#111827", linestyle="--", linewidth=1.4, label=f"Mean: {mean_val:.2f}")
        ax.axvline(med_val, color="#DC2626", linestyle=":", linewidth=1.6, label=f"Median: {med_val:.2f}")
        ax.set_title(col, fontweight="bold")
        ax.set_ylabel("Frequency")
        ax.legend(fontsize=8)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Numeric Feature Distributions", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = charts_dir / "numeric_distributions.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return ChartArtifact(
        title="Numeric Distributions",
        path=out_path,
        description="Histograms with mean and median markers across numeric columns.",
    )


def _plot_outlier_boxplots(
    df: pd.DataFrame,
    numeric_cols: list[str],
    charts_dir: Path,
    dpi: int,
) -> ChartArtifact | None:
    if not numeric_cols:
        return None

    n = len(numeric_cols)
    ncols = min(3, n)
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, col in enumerate(numeric_cols):
        ax = axes_flat[idx]
        data = df[col].dropna().astype(float)
        bp = ax.boxplot(
            data,
            patch_artist=True,
            boxprops={"facecolor": PALETTE[idx % len(PALETTE)], "alpha": 0.65},
            medianprops={"color": "#111827", "linewidth": 1.6},
        )
        _ = bp
        ax.set_title(col, fontweight="bold")
        ax.set_xticks([])
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Numeric Spread & Residual Outliers", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = charts_dir / "outlier_boxplots.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return ChartArtifact(
        title="Numeric Boxplots",
        path=out_path,
        description="Boxplots illustrating interquartile ranges and residual spread after cleaning.",
    )


def _plot_correlation_heatmap(
    report: AnalyticsReport,
    charts_dir: Path,
    dpi: int,
) -> ChartArtifact | None:
    if len(report.correlation_matrix) < 2:
        return None

    cols = list(report.correlation_matrix.keys())
    matrix = np.array(
        [[report.correlation_matrix[r].get(c) or 0.0 for c in cols] for r in cols],
        dtype=float,
    )

    size = max(5.5, 0.9 * len(cols) + 2)
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    im = ax.imshow(matrix, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")

    ax.set_xticks(np.arange(len(cols)))
    ax.set_yticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, rotation=35, ha="right", fontsize=9)
    ax.set_yticklabels(cols, fontsize=9)

    for i in range(len(cols)):
        for j in range(len(cols)):
            val = matrix[i, j]
            text_color = "white" if abs(val) > 0.55 else "#111827"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=text_color, fontsize=8)

    ax.set_title("Pearson Correlation Matrix", fontweight="bold", pad=12)
    fig.tight_layout()
    out_path = charts_dir / "correlation_heatmap.png"
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return ChartArtifact(
        title="Correlation Heatmap",
        path=out_path,
        description="Pairwise Pearson correlations across numeric variables.",
    )


def _plot_categorical_breakdown(
    report: AnalyticsReport,
    max_charts: int,
    charts_dir: Path,
    dpi: int,
) -> ChartArtifact | None:
    cat_cols = [
        (col, meta)
        for col, meta in report.categorical_summary.items()
        if meta.get("top_categories")
    ][:max_charts]
    if not cat_cols:
        return None

    n = len(cat_cols)
    ncols = 2 if n > 1 else 1
    nrows = math.ceil(n / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(6.2 * ncols, 3.8 * nrows))
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, (col, meta) in enumerate(cat_cols):
        ax = axes_flat[idx]
        items = meta["top_categories"][:8]
        labels = [item["value"] for item in items]
        counts = [item["count"] for item in items]
        y = np.arange(len(labels))
        ax.barh(y, counts, color=PALETTE[idx % len(PALETTE)], alpha=0.85)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("Record Count")
        ax.set_title(f"{col} (Top {len(labels)})", fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35)

    for j in range(n, len(axes_flat)):
        axes_flat[j].set_visible(False)

    fig.suptitle("Categorical Feature Breakdown", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    out_path = charts_dir / "categorical_breakdown.png"
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return ChartArtifact(
        title="Categorical Breakdown",
        path=out_path,
        description="Top category frequencies across key categorical columns.",
    )


def _plot_time_series_trends(
    report: AnalyticsReport,
    charts_dir: Path,
    dpi: int,
) -> ChartArtifact | None:
    trends = report.time_series_trends
    periods = trends.get("periods") if trends else None
    if not periods or len(periods) < 2:
        return None

    dates = [p["period"] for p in periods]
    counts = [p["record_count"] for p in periods]
    primary_metric = trends.get("primary_metric")
    sum_key = f"{primary_metric}_sum" if primary_metric else None

    fig, ax1 = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(dates))

    ax1.bar(x, counts, color="#93C5FD", alpha=0.6, label="Record Volume")
    ax1.set_ylabel("Record Count", color="#1D4ED8")
    ax1.tick_params(axis="y", labelcolor="#1D4ED8")

    if sum_key and all(sum_key in p for p in periods):
        metric_vals = [p[sum_key] or 0.0 for p in periods]
        ax2 = ax1.twinx()
        ax2.plot(x, metric_vals, color="#0D9488", marker="o", linewidth=2.2, label=f"{primary_metric} (Sum)")
        ax2.set_ylabel(f"{primary_metric} (Sum)", color="#0F766E")
        ax2.tick_params(axis="y", labelcolor="#0F766E")

    step = max(1, len(dates) // 10)
    ax1.set_xticks(x[::step])
    ax1.set_xticklabels(dates[::step], rotation=30, ha="right", fontsize=8)
    ax1.set_title(
        f"Time-Series Trend ({trends.get('date_column')} | freq={trends.get('frequency')})",
        fontweight="bold",
        pad=12,
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    out_path = charts_dir / "time_series_trends.png"
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)
    return ChartArtifact(
        title="Time-Series Trends",
        path=out_path,
        description="Resampled record volume and primary metric trend over time.",
    )


def generate_charts(
    df: pd.DataFrame,
    report: AnalyticsReport,
    charts_dir: str | Path,
    config: VisualizationConfig,
    audit: CleaningAudit | None = None,
) -> list[ChartArtifact]:
    """Generate all applicable exploratory Matplotlib charts and return their metadata."""
    if not config.enabled:
        return []

    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _apply_style(config.style)

    numeric_cols = list(report.numeric_summary.keys())[: config.max_numeric_charts]
    artifacts: list[ChartArtifact] = []

    if audit is not None:
        art = _plot_missing_data_audit(audit, out_dir, dpi=config.dpi)
        if art:
            artifacts.append(art)

    for maybe_art in (
        _plot_numeric_distributions(df, numeric_cols, out_dir, dpi=config.dpi),
        _plot_outlier_boxplots(df, numeric_cols, out_dir, dpi=config.dpi),
        _plot_correlation_heatmap(report, out_dir, dpi=config.dpi),
        _plot_categorical_breakdown(report, config.max_categorical_charts, out_dir, dpi=config.dpi),
        _plot_time_series_trends(report, out_dir, dpi=config.dpi),
    ):
        if maybe_art is not None:
            artifacts.append(maybe_art)

    return artifacts
