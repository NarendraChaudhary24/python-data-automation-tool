"""End-to-end data engineering and analytics pipeline orchestrator."""

from __future__ import annotations

import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from data_automation.analytics import AnalyticsReport, analyze_dataset
from data_automation.cleaning import CleaningAudit, clean_dataset
from data_automation.config import PipelineConfig
from data_automation.dashboard import DatasetDashboardInput, write_run_dashboard
from data_automation.ingestion import ingest_datasets
from data_automation.reporting import DatasetExportArtifacts, write_dataset_outputs
from data_automation.visualization import generate_charts


@dataclass
class DatasetRunSummary:
    """Summary of processing results for a single dataset within a pipeline run."""

    dataset_name: str
    source_path: str
    file_format: str
    rows_before: int
    rows_after: int
    duplicates_removed: int
    imputed_total_cells: int
    outliers_total_detected: int
    charts_generated: list[str]
    cleaned_files: dict[str, str]
    metrics_json_path: str | None
    markdown_report_path: str | None
    dashboard_html_path: str | None = None


@dataclass
class PipelineRunResult:
    """Complete execution metadata and artifact locations for a pipeline run."""

    pipeline_name: str
    run_id: str
    status: str
    started_at: str
    finished_at: str
    duration_seconds: float
    run_dir: Path
    manifest_path: Path
    dashboard_html_path: Path | None = None
    latest_dashboard_path: Path | None = None
    datasets: list[DatasetRunSummary] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["run_dir"] = str(self.run_dir)
        data["manifest_path"] = str(self.manifest_path)
        data["dashboard_html_path"] = (
            str(self.dashboard_html_path) if self.dashboard_html_path else None
        )
        data["latest_dashboard_path"] = (
            str(self.latest_dashboard_path) if self.latest_dashboard_path else None
        )
        return data


def _configure_logger(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("data_automation")
    logger.setLevel(logging.INFO)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    resolved_log = str(log_path.resolve())
    has_file_handler = any(
        isinstance(h, logging.FileHandler) and getattr(h, "baseFilename", None) == resolved_log
        for h in logger.handlers
    )
    if not has_file_handler:
        fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        file_handler = logging.FileHandler(resolved_log, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    if not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in logger.handlers):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(logging.Formatter("%(levelname)s | %(message)s"))
        logger.addHandler(stream_handler)

    return logger


class DataAutomationPipeline:
    """Orchestrates ingestion, cleaning, analytics, visualization, and reporting."""

    def __init__(self, config: PipelineConfig, base_dir: Path | None = None) -> None:
        self.config = config
        self.config.validate()
        self.base_dir = base_dir or Path.cwd()

    def _resolve_output_dir(self) -> Path:
        out_path = Path(self.config.output.output_dir)
        if not out_path.is_absolute():
            return (self.base_dir / out_path).resolve()
        return out_path.resolve()

    def run(self) -> PipelineRunResult:
        """Execute the full pipeline once and persist all artifacts and manifest."""
        started_wall = datetime.now(timezone.utc)
        t0 = time.perf_counter()

        out_root = self._resolve_output_dir()
        run_id = f"{started_wall.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
        run_dir = out_root / "runs" / run_id
        run_dir.mkdir(parents=True, exist_ok=True)

        logger = _configure_logger(out_root / "logs" / "pipeline.log")
        logger.info("Starting pipeline '%s' (run_id=%s)", self.config.name, run_id)

        ingested = ingest_datasets(self.config.ingestion, base_dir=self.base_dir)
        logger.info("Ingested %d dataset(s)", len(ingested))

        summaries: list[DatasetRunSummary] = []
        dashboard_inputs: list[DatasetDashboardInput] = []

        for ds in ingested:
            ds_dir = run_dir / ds.name
            charts_dir = ds_dir / "charts"
            logger.info("Processing '%s' (%s, %d rows)", ds.name, ds.file_format, ds.row_count)

            clean_res = clean_dataset(ds.dataframe, self.config.cleaning)
            audit: CleaningAudit = clean_res.audit

            report: AnalyticsReport = analyze_dataset(
                dataset_name=ds.name,
                df=clean_res.dataframe,
                config=self.config.analytics,
                audit=audit,
            )

            charts = generate_charts(
                df=clean_res.dataframe,
                report=report,
                charts_dir=charts_dir,
                config=self.config.visualization,
                audit=audit,
            )

            exports: DatasetExportArtifacts = write_dataset_outputs(
                df_cleaned=clean_res.dataframe,
                report=report,
                audit=audit,
                charts=charts,
                dataset_dir=ds_dir,
                output_config=self.config.output,
            )

            dashboard_inputs.append(
                DatasetDashboardInput(
                    dataset_name=ds.name,
                    file_format=ds.file_format,
                    source_path=str(ds.source_path),
                    dataset_dir=ds_dir,
                    report=report,
                    audit=audit,
                    charts=charts,
                    exports=exports,
                )
            )

            summaries.append(
                DatasetRunSummary(
                    dataset_name=ds.name,
                    source_path=str(ds.source_path),
                    file_format=ds.file_format,
                    rows_before=audit.rows_before,
                    rows_after=audit.rows_after,
                    duplicates_removed=audit.duplicates_removed,
                    imputed_total_cells=sum(audit.imputed_counts.values()),
                    outliers_total_detected=sum(audit.outliers_detected.values()),
                    charts_generated=[str(p) for p in exports.chart_paths],
                    cleaned_files={fmt: str(p) for fmt, p in exports.cleaned_files.items()},
                    metrics_json_path=str(exports.metrics_json_path) if exports.metrics_json_path else None,
                    markdown_report_path=(
                        str(exports.markdown_report_path) if exports.markdown_report_path else None
                    ),
                )
            )

        finished_wall = datetime.now(timezone.utc)
        duration = round(time.perf_counter() - t0, 3)
        manifest_path = run_dir / "pipeline_manifest.json"

        run_dashboard_path: Path | None = None
        latest_dashboard_path: Path | None = None
        if self.config.output.generate_html_dashboard and dashboard_inputs:
            run_dashboard_path, latest_dashboard_path, per_ds_html = write_run_dashboard(
                pipeline_name=self.config.name,
                run_id=run_id,
                finished_at=finished_wall.isoformat(),
                duration_seconds=duration,
                items=dashboard_inputs,
                run_dir=run_dir,
                output_root=out_root,
            )
            for summary in summaries:
                ds_html = per_ds_html.get(summary.dataset_name)
                if ds_html:
                    summary.dashboard_html_path = str(ds_html)

        result = PipelineRunResult(
            pipeline_name=self.config.name,
            run_id=run_id,
            status="success",
            started_at=started_wall.isoformat(),
            finished_at=finished_wall.isoformat(),
            duration_seconds=duration,
            run_dir=run_dir,
            manifest_path=manifest_path,
            dashboard_html_path=run_dashboard_path,
            latest_dashboard_path=latest_dashboard_path,
            datasets=summaries,
        )

        manifest_path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
        latest_pointer = out_root / "latest_run.json"
        latest_pointer.write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "run_dir": str(run_dir),
                    "manifest_path": str(manifest_path),
                    "dashboard_html_path": str(run_dashboard_path) if run_dashboard_path else None,
                    "latest_dashboard_path": str(latest_dashboard_path) if latest_dashboard_path else None,
                    "finished_at": finished_wall.isoformat(),
                    "status": "success",
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        logger.info("Completed pipeline '%s' in %.3fs -> %s", self.config.name, duration, run_dir)
        return result
