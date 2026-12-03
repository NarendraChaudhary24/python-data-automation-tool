"""Configuration schema, loading, and validation for YAML and JSON configs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

VALID_NUMERIC_IMPUTATIONS = {"mean", "median", "zero", "ffill", "drop"}
VALID_CATEGORICAL_IMPUTATIONS = {"mode", "unknown", "ffill", "drop"}
VALID_OUTLIER_METHODS = {"none", "iqr", "zscore"}
VALID_OUTLIER_ACTIONS = {"clip", "flag", "remove"}
VALID_EXPORT_FORMATS = {"csv", "xlsx", "json"}
VALID_SCHEDULE_MODES = {"interval", "daily"}


@dataclass
class IngestionConfig:
    """Settings controlling raw dataset discovery and reading."""

    input_paths: list[str] = field(default_factory=list)
    excel_sheet: str | int = 0
    encoding: str = "utf-8"


@dataclass
class CleaningConfig:
    """Settings controlling deduplication, imputation, and outlier handling."""

    drop_duplicates: bool = True
    strip_whitespace: bool = True
    auto_parse_dates: bool = True
    parse_dates: list[str] = field(default_factory=list)
    numeric_imputation: str = "median"
    categorical_imputation: str = "mode"
    column_imputation: dict[str, str] = field(default_factory=dict)
    outlier_method: str = "iqr"
    outlier_action: str = "clip"
    outlier_threshold: float = 1.5
    outlier_columns: list[str] = field(default_factory=list)
    exclude_id_columns: list[str] = field(
        default_factory=lambda: ["order_id", "customer_id", "return_id", "event_id", "id"]
    )


@dataclass
class AnalyticsConfig:
    """Settings controlling statistical summaries, grouping, and trends."""

    percentiles: list[float] = field(default_factory=lambda: [0.05, 0.25, 0.5, 0.75, 0.95])
    group_by_columns: list[str] = field(default_factory=list)
    metric_columns: list[str] = field(default_factory=list)
    date_column: str | None = None
    time_freq: str = "W"
    top_n_categories: int = 10


@dataclass
class VisualizationConfig:
    """Settings controlling Matplotlib exploratory chart generation."""

    enabled: bool = True
    dpi: int = 150
    style: str = "seaborn-v0_8-whitegrid"
    max_numeric_charts: int = 6
    max_categorical_charts: int = 4


@dataclass
class OutputConfig:
    """Settings controlling cleaned data exports and reports."""

    output_dir: str = "outputs"
    export_cleaned_formats: list[str] = field(default_factory=lambda: ["csv"])
    generate_markdown_report: bool = True
    generate_json_metrics: bool = True
    generate_html_dashboard: bool = True


@dataclass
class ScheduleConfig:
    """Settings controlling scheduled pipeline execution."""

    mode: str = "interval"
    interval_seconds: int = 3600
    daily_time: str = "02:00"
    max_runs: int | None = None
    run_immediately: bool = True


@dataclass
class PipelineConfig:
    """Top-level configuration for the data automation pipeline."""

    name: str = "data-automation-pipeline"
    ingestion: IngestionConfig = field(default_factory=IngestionConfig)
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    analytics: AnalyticsConfig = field(default_factory=AnalyticsConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    output: OutputConfig = field(default_factory=OutputConfig)
    schedule: ScheduleConfig = field(default_factory=ScheduleConfig)

    def validate(self) -> None:
        """Validate all configuration sections and raise ValueError on invalid values."""
        if not self.name or not self.name.strip():
            raise ValueError("Pipeline 'name' must be a non-empty string.")

        if not self.ingestion.input_paths:
            raise ValueError("ingestion.input_paths must contain at least one path or glob.")

        if self.cleaning.numeric_imputation not in VALID_NUMERIC_IMPUTATIONS:
            raise ValueError(
                f"cleaning.numeric_imputation must be one of {sorted(VALID_NUMERIC_IMPUTATIONS)}."
            )

        if self.cleaning.categorical_imputation not in VALID_CATEGORICAL_IMPUTATIONS:
            raise ValueError(
                "cleaning.categorical_imputation must be one of "
                f"{sorted(VALID_CATEGORICAL_IMPUTATIONS)}."
            )

        valid_col_strategies = VALID_NUMERIC_IMPUTATIONS | VALID_CATEGORICAL_IMPUTATIONS
        for col, strategy in self.cleaning.column_imputation.items():
            if strategy not in valid_col_strategies:
                raise ValueError(
                    f"Invalid imputation strategy '{strategy}' for column '{col}'. "
                    f"Must be one of {sorted(valid_col_strategies)}."
                )

        if self.cleaning.outlier_method not in VALID_OUTLIER_METHODS:
            raise ValueError(
                f"cleaning.outlier_method must be one of {sorted(VALID_OUTLIER_METHODS)}."
            )

        if self.cleaning.outlier_action not in VALID_OUTLIER_ACTIONS:
            raise ValueError(
                f"cleaning.outlier_action must be one of {sorted(VALID_OUTLIER_ACTIONS)}."
            )

        if self.cleaning.outlier_threshold <= 0:
            raise ValueError("cleaning.outlier_threshold must be positive.")

        for p in self.analytics.percentiles:
            if not (0.0 <= p <= 1.0):
                raise ValueError(f"Percentile {p} must be between 0.0 and 1.0.")

        if self.analytics.top_n_categories < 1:
            raise ValueError("analytics.top_n_categories must be >= 1.")

        if self.visualization.dpi < 50:
            raise ValueError("visualization.dpi must be >= 50.")

        for fmt in self.output.export_cleaned_formats:
            if fmt.lower() not in VALID_EXPORT_FORMATS:
                raise ValueError(
                    f"Unsupported export format '{fmt}'. Must be one of {sorted(VALID_EXPORT_FORMATS)}."
                )

        if self.schedule.mode not in VALID_SCHEDULE_MODES:
            raise ValueError(
                f"schedule.mode must be one of {sorted(VALID_SCHEDULE_MODES)}."
            )

        if self.schedule.interval_seconds < 1:
            raise ValueError("schedule.interval_seconds must be >= 1.")

        if not re.fullmatch(r"([01]\d|2[0-3]):[0-5]\d", self.schedule.daily_time):
            raise ValueError("schedule.daily_time must be in HH:MM 24-hour format.")

        if self.schedule.max_runs is not None and self.schedule.max_runs < 1:
            raise ValueError("schedule.max_runs must be >= 1 or null.")


def _build_section(cls: type, data: dict[str, Any] | None) -> Any:
    if not data:
        return cls()
    valid_fields = {f_name for f_name in cls.__dataclass_fields__}
    unknown = set(data.keys()) - valid_fields
    if unknown:
        raise ValueError(f"Unknown keys in {cls.__name__}: {sorted(unknown)}")
    return cls(**data)


def config_from_dict(raw: dict[str, Any]) -> PipelineConfig:
    """Build and validate a PipelineConfig from a dictionary."""
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a mapping/object.")

    allowed_root = {
        "name",
        "ingestion",
        "cleaning",
        "analytics",
        "visualization",
        "output",
        "schedule",
    }
    unknown_root = set(raw.keys()) - allowed_root
    if unknown_root:
        raise ValueError(f"Unknown top-level config keys: {sorted(unknown_root)}")

    config = PipelineConfig(
        name=raw.get("name", "data-automation-pipeline"),
        ingestion=_build_section(IngestionConfig, raw.get("ingestion")),
        cleaning=_build_section(CleaningConfig, raw.get("cleaning")),
        analytics=_build_section(AnalyticsConfig, raw.get("analytics")),
        visualization=_build_section(VisualizationConfig, raw.get("visualization")),
        output=_build_section(OutputConfig, raw.get("output")),
        schedule=_build_section(ScheduleConfig, raw.get("schedule")),
    )
    config.validate()
    return config


def load_config(path: str | Path) -> PipelineConfig:
    """Load a YAML or JSON pipeline configuration file and validate it."""
    config_path = Path(path)
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    suffix = config_path.suffix.lower()
    text = config_path.read_text(encoding="utf-8")

    if suffix in {".yaml", ".yml"}:
        raw = yaml.safe_load(text) or {}
    elif suffix == ".json":
        raw = json.loads(text)
    else:
        raise ValueError(
            f"Unsupported config file extension '{suffix}'. Use .yaml, .yml, or .json."
        )

    return config_from_dict(raw)
