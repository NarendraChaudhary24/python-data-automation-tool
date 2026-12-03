"""Tests for the built-in PipelineScheduler."""

from datetime import datetime
from pathlib import Path

from data_automation.config import IngestionConfig, OutputConfig, PipelineConfig, ScheduleConfig
from data_automation.pipeline import PipelineRunResult
from data_automation.scheduler import PipelineScheduler, compute_next_daily_run


def test_compute_next_daily_run() -> None:
    morning = datetime(2026, 6, 1, 8, 0, 0)
    assert compute_next_daily_run(morning, "09:30") == datetime(2026, 6, 1, 9, 30, 0)

    evening = datetime(2026, 6, 1, 22, 0, 0)
    assert compute_next_daily_run(evening, "09:30") == datetime(2026, 6, 2, 9, 30, 0)


def test_scheduler_interval_runs_and_records_history(tmp_path: Path) -> None:
    cfg = PipelineConfig(
        name="sched-test",
        ingestion=IngestionConfig(input_paths=["dummy.csv"]),
        output=OutputConfig(output_dir=str(tmp_path / "out")),
        schedule=ScheduleConfig(
            mode="interval",
            interval_seconds=60,
            max_runs=3,
            run_immediately=True,
        ),
    )

    calls = 0
    sleeps: list[float] = []

    def fake_runner() -> PipelineRunResult:
        nonlocal calls
        calls += 1
        return PipelineRunResult(
            pipeline_name="sched-test",
            run_id=f"run-{calls}",
            status="success",
            started_at="2026-06-01T00:00:00Z",
            finished_at="2026-06-01T00:00:01Z",
            duration_seconds=0.1,
            run_dir=tmp_path,
            manifest_path=tmp_path / "manifest.json",
            datasets=[],
        )

    scheduler = PipelineScheduler(cfg, base_dir=tmp_path, runner=fake_runner)
    records = scheduler.run_loop(sleep_fn=lambda s: sleeps.append(s))

    assert calls == 3
    assert len(records) == 3
    assert sleeps == [60.0, 60.0]
    history_lines = (tmp_path / "out" / "schedule_history.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(history_lines) == 3
