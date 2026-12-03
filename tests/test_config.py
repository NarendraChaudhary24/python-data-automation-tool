"""Tests for configuration loading and validation."""

import json
from pathlib import Path

import pytest

from data_automation.config import config_from_dict, load_config


def test_load_yaml_config(tmp_path: Path) -> None:
    cfg_file = tmp_path / "pipeline.yaml"
    cfg_file.write_text(
        """
name: test-pipeline
ingestion:
  input_paths:
    - data/sample.csv
cleaning:
  numeric_imputation: mean
  outlier_method: zscore
  outlier_threshold: 3.0
output:
  export_cleaned_formats: [csv, json]
schedule:
  mode: daily
  daily_time: "06:30"
""",
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)
    assert cfg.name == "test-pipeline"
    assert cfg.cleaning.numeric_imputation == "mean"
    assert cfg.cleaning.outlier_method == "zscore"
    assert cfg.schedule.mode == "daily"
    assert cfg.schedule.daily_time == "06:30"


def test_load_json_config(tmp_path: Path) -> None:
    cfg_file = tmp_path / "pipeline.json"
    cfg_file.write_text(
        json.dumps(
            {
                "name": "json-pipeline",
                "ingestion": {"input_paths": ["file.csv"]},
                "output": {"export_cleaned_formats": ["xlsx"]},
            }
        ),
        encoding="utf-8",
    )

    cfg = load_config(cfg_file)
    assert cfg.name == "json-pipeline"
    assert cfg.output.export_cleaned_formats == ["xlsx"]


def test_invalid_config_raises() -> None:
    with pytest.raises(ValueError, match="input_paths"):
        config_from_dict({"name": "bad", "ingestion": {"input_paths": []}})

    with pytest.raises(ValueError, match="numeric_imputation"):
        config_from_dict(
            {
                "ingestion": {"input_paths": ["a.csv"]},
                "cleaning": {"numeric_imputation": "magic"},
            }
        )

    with pytest.raises(ValueError, match="daily_time"):
        config_from_dict(
            {
                "ingestion": {"input_paths": ["a.csv"]},
                "schedule": {"daily_time": "25:99"},
            }
        )
