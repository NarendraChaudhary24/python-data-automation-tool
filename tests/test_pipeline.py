"""End-to-end integration tests for DataAutomationPipeline and CLI."""

import json
from pathlib import Path

from data_automation.cli import main as cli_main
from data_automation.config import (
    AnalyticsConfig,
    CleaningConfig,
    IngestionConfig,
    OutputConfig,
    PipelineConfig,
    VisualizationConfig,
)
from data_automation.pipeline import DataAutomationPipeline
from data_automation.sample_data import generate_ecommerce_datasets


def test_end_to_end_pipeline_with_sample_data(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "outputs"
    paths = generate_ecommerce_datasets(output_dir=raw_dir, rows=80, seed=7)

    cfg = PipelineConfig(
        name="integration-test",
        ingestion=IngestionConfig(input_paths=[str(p) for p in paths.values()]),
        cleaning=CleaningConfig(),
        analytics=AnalyticsConfig(group_by_columns=["category", "region", "event_type"]),
        visualization=VisualizationConfig(dpi=90),
        output=OutputConfig(
            output_dir=str(out_dir),
            export_cleaned_formats=["csv", "xlsx", "json"],
        ),
    )

    result = DataAutomationPipeline(cfg, base_dir=tmp_path).run()
    assert result.status == "success"
    assert len(result.datasets) == 3
    assert result.manifest_path.exists()
    assert (out_dir / "latest_run.json").exists()
    assert result.dashboard_html_path and result.dashboard_html_path.exists()
    assert result.latest_dashboard_path and result.latest_dashboard_path.exists()

    latest_html = result.latest_dashboard_path.read_text(encoding="utf-8")
    assert "integration-test" in latest_html
    assert "missing_data_audit.png" in latest_html

    for ds in result.datasets:
        assert ds.rows_after > 0
        assert ds.metrics_json_path and Path(ds.metrics_json_path).exists()
        assert ds.markdown_report_path and Path(ds.markdown_report_path).exists()
        assert ds.dashboard_html_path and Path(ds.dashboard_html_path).exists()
        assert len(ds.cleaned_files) == 3
        assert len(ds.charts_generated) >= 4
        metrics = json.loads(Path(ds.metrics_json_path).read_text(encoding="utf-8"))
        assert metrics["overview"]["total_missing_cells"] == 0


def test_cli_validate_inspect_and_run(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    paths = generate_ecommerce_datasets(output_dir=raw_dir, rows=40, seed=11)

    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(
        f"""
name: cli-test
ingestion:
  input_paths:
    - {paths['csv'].as_posix()}
output:
  output_dir: {out_dir.as_posix()}
  export_cleaned_formats: [csv]
""",
        encoding="utf-8",
    )

    assert cli_main(["validate-config", "--config", str(cfg_path)]) == 0
    assert cli_main(["inspect", "--input", str(paths["csv"])]) == 0
    assert cli_main(["run", "--config", str(cfg_path)]) == 0
    assert (out_dir / "latest_run.json").exists()
