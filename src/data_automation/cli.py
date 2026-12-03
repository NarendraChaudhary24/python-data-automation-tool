"""Command-line interface for the Python Data Automation Tool."""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import sys
import webbrowser
from pathlib import Path
from typing import Sequence

from data_automation.analytics import analyze_dataset
from data_automation.cleaning import clean_dataset
from data_automation.config import AnalyticsConfig, CleaningConfig, load_config
from data_automation.ingestion import load_dataset
from data_automation.pipeline import DataAutomationPipeline
from data_automation.sample_data import generate_ecommerce_datasets
from data_automation.scheduler import PipelineScheduler


def _cmd_run(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    base_dir = config_path.parent.parent if config_path.parent.name == "config" else config_path.parent

    if args.input:
        config.ingestion.input_paths = list(args.input)
        base_dir = Path.cwd()
    if args.output:
        config.output.output_dir = args.output

    config.validate()
    result = DataAutomationPipeline(config, base_dir=base_dir).run()

    print(f"Pipeline '{result.pipeline_name}' completed ({result.run_id}) in {result.duration_seconds}s")
    print(f"Run directory: {result.run_dir}")
    if result.latest_dashboard_path:
        print(f"Website report: {result.latest_dashboard_path}")
    for ds in result.datasets:
        print(
            f"  - {ds.dataset_name} ({ds.file_format}): "
            f"{ds.rows_before} -> {ds.rows_after} rows | "
            f"imputed={ds.imputed_total_cells} | outliers={ds.outliers_total_detected} | "
            f"charts={len(ds.charts_generated)}"
        )
    return 0


def _cmd_schedule(args: argparse.Namespace) -> int:
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    base_dir = config_path.parent.parent if config_path.parent.name == "config" else config_path.parent

    if args.interval_seconds is not None:
        config.schedule.mode = "interval"
        config.schedule.interval_seconds = args.interval_seconds
    if args.daily is not None:
        config.schedule.mode = "daily"
        config.schedule.daily_time = args.daily
    if args.max_runs is not None:
        config.schedule.max_runs = args.max_runs
    if args.no_immediate:
        config.schedule.run_immediately = False

    config.validate()
    print(
        f"Starting scheduler: mode={config.schedule.mode}, "
        f"interval={config.schedule.interval_seconds}s, daily={config.schedule.daily_time}, "
        f"max_runs={config.schedule.max_runs}"
    )
    records = PipelineScheduler(config, base_dir=base_dir).run_loop()
    print(f"Scheduler finished after {len(records)} run(s).")
    return 0


def _cmd_generate_sample(args: argparse.Namespace) -> int:
    paths = generate_ecommerce_datasets(
        output_dir=args.output_dir,
        rows=args.rows,
        seed=args.seed,
    )
    print("Generated sample datasets:")
    for fmt, p in paths.items():
        print(f"  - {fmt.upper()}: {p.resolve()}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    ds = load_dataset(args.input, excel_sheet=args.sheet)
    cleaned = clean_dataset(ds.dataframe, CleaningConfig())
    report = analyze_dataset(ds.name, cleaned.dataframe, AnalyticsConfig(), audit=cleaned.audit)
    payload = {
        "dataset_name": ds.name,
        "source_path": str(ds.source_path),
        "file_format": ds.file_format,
        "raw_shape": [ds.row_count, ds.column_count],
        "cleaning_audit": cleaned.audit.to_dict(),
        "numeric_summary": report.numeric_summary,
        "categorical_summary": report.categorical_summary,
    }
    print(json.dumps(payload, indent=2))
    return 0


def _cmd_validate_config(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    print(f"Configuration '{config.name}' is valid ({len(config.ingestion.input_paths)} input path(s)).")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    out_dir = Path(args.output).resolve()
    if not out_dir.exists():
        raise FileNotFoundError(f"Output directory not found: {out_dir}. Run the pipeline first.")

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(out_dir))
    with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as httpd:
        url = f"http://127.0.0.1:{args.port}/"
        print(f"Serving website dashboard at {url} (Press Ctrl+C to stop)")
        if args.open:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("\nStopped website server.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="data-pipeline",
        description="Automated Python data processing, cleaning, analytics, and chart pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="Run the data analysis pipeline once.")
    run_p.add_argument("--config", default="config/pipeline_config.yaml", help="Path to YAML or JSON config.")
    run_p.add_argument("--input", nargs="+", help="Override input file(s), directory, or glob.")
    run_p.add_argument("--output", help="Override output directory.")
    run_p.set_defaults(func=_cmd_run)

    sched_p = sub.add_parser("schedule", help="Run the pipeline on a recurring schedule.")
    sched_p.add_argument("--config", default="config/pipeline_config.yaml", help="Path to YAML or JSON config.")
    sched_p.add_argument("--interval-seconds", type=int, help="Run every N seconds.")
    sched_p.add_argument("--daily", help="Run daily at HH:MM (24-hour format).")
    sched_p.add_argument("--max-runs", type=int, help="Stop after N scheduled runs.")
    sched_p.add_argument("--no-immediate", action="store_true", help="Wait for first interval before running.")
    sched_p.set_defaults(func=_cmd_schedule)

    gen_p = sub.add_parser("generate-sample", help="Generate sample messy e-commerce CSV, XLSX, and JSON files.")
    gen_p.add_argument("--output-dir", default="data/raw", help="Target directory for sample files.")
    gen_p.add_argument("--rows", type=int, default=500, help="Number of base sales rows to generate.")
    gen_p.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    gen_p.set_defaults(func=_cmd_generate_sample)

    insp_p = sub.add_parser("inspect", help="Quickly profile a CSV, XLSX, or JSON dataset.")
    insp_p.add_argument("--input", required=True, help="Path to dataset file.")
    insp_p.add_argument("--sheet", default=0, help="Excel sheet name or index (default 0).")
    insp_p.set_defaults(func=_cmd_inspect)

    val_p = sub.add_parser("validate-config", help="Validate a YAML or JSON pipeline config file.")
    val_p.add_argument("--config", required=True, help="Path to YAML or JSON config.")
    val_p.set_defaults(func=_cmd_validate_config)

    serve_p = sub.add_parser("serve", help="Serve the generated HTML website dashboard locally.")
    serve_p.add_argument("--output", default="outputs", help="Outputs directory containing index.html.")
    serve_p.add_argument("--port", type=int, default=8050, help="Local HTTP port (default 8050).")
    serve_p.add_argument("--open", action="store_true", help="Open the dashboard in the default browser.")
    serve_p.set_defaults(func=_cmd_serve)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    if not effective_argv:
        effective_argv = ["run", "--config", "config/pipeline_config.yaml"]

    parser = build_parser()
    args = parser.parse_args(effective_argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
