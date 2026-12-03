"""Built-in pipeline scheduler for interval and daily automated execution."""

from __future__ import annotations

import json
import logging
import threading
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Callable

from data_automation.config import PipelineConfig
from data_automation.pipeline import DataAutomationPipeline, PipelineRunResult


@dataclass
class ScheduleRecord:
    """Single scheduled execution outcome."""

    run_number: int
    triggered_at: str
    status: str
    run_id: str | None = None
    duration_seconds: float | None = None
    error: str | None = None


def compute_next_daily_run(now: datetime, daily_time: str) -> datetime:
    """Return the next datetime matching HH:MM local time strictly after now."""
    hour_str, minute_str = daily_time.split(":")
    target = now.replace(hour=int(hour_str), minute=int(minute_str), second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return target


class PipelineScheduler:
    """Runs DataAutomationPipeline on a recurring interval or daily schedule."""

    def __init__(
        self,
        config: PipelineConfig,
        base_dir: Path | None = None,
        runner: Callable[[], PipelineRunResult] | None = None,
    ) -> None:
        self.config = config
        self.config.validate()
        self.base_dir = base_dir or Path.cwd()
        self._runner = runner or (lambda: DataAutomationPipeline(config, base_dir=self.base_dir).run())
        self.logger = logging.getLogger("data_automation.scheduler")

    def _history_path(self) -> Path:
        out_dir = Path(self.config.output.output_dir)
        if not out_dir.is_absolute():
            out_dir = self.base_dir / out_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / "schedule_history.jsonl"

    def _append_history(self, record: ScheduleRecord) -> None:
        history_file = self._history_path()
        with history_file.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(asdict(record)) + "\n")

    def _execute_once(self, run_number: int, now: datetime) -> ScheduleRecord:
        t0 = time.perf_counter()
        try:
            res = self._runner()
            record = ScheduleRecord(
                run_number=run_number,
                triggered_at=now.isoformat(),
                status="success",
                run_id=res.run_id,
                duration_seconds=res.duration_seconds,
            )
        except Exception as exc:  # pragma: no cover - defensive runtime isolation
            self.logger.exception("Scheduled run #%d failed: %s", run_number, exc)
            record = ScheduleRecord(
                run_number=run_number,
                triggered_at=now.isoformat(),
                status="failed",
                duration_seconds=round(time.perf_counter() - t0, 3),
                error=str(exc),
            )
        self._append_history(record)
        return record

    def run_loop(
        self,
        stop_event: threading.Event | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> list[ScheduleRecord]:
        """Execute scheduled runs until max_runs is reached or stopped."""
        event = stop_event or threading.Event()
        wait_fn = sleep_fn or (lambda secs: event.wait(timeout=max(0.0, secs)))
        clock = now_fn or datetime.now

        sched = self.config.schedule
        records: list[ScheduleRecord] = []
        run_number = 0

        def should_stop() -> bool:
            if event.is_set():
                return True
            if sched.max_runs is not None and run_number >= sched.max_runs:
                return True
            return False

        try:
            if sched.run_immediately and not should_stop():
                run_number += 1
                records.append(self._execute_once(run_number, clock()))

            while not should_stop():
                now = clock()
                if sched.mode == "interval":
                    wait_seconds = float(sched.interval_seconds)
                else:
                    next_dt = compute_next_daily_run(now, sched.daily_time)
                    wait_seconds = max(0.0, (next_dt - now).total_seconds())

                wait_fn(wait_seconds)
                if should_stop():
                    break

                run_number += 1
                records.append(self._execute_once(run_number, clock()))
        except KeyboardInterrupt:
            self.logger.info("Scheduler stopped by user interrupt.")

        return records
