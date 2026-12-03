# Python Automation Tool for Data Analysis

An automated data engineering and analytics pipeline built with **Python, Pandas, NumPy, and Matplotlib** to eliminate repetitive manual analysis through configurable, scheduled workflows.

## Key Capabilities

- **Multi-Format Raw Ingestion**: Discovers and ingests `.csv`, `.xlsx`/`.xls`, and `.json`/`.jsonl` datasets (single files, directories, or glob patterns) with schema and memory profiling.
- **Automated Data Cleaning & Imputation**:
  - Whitespace trimming and empty-string normalization
  - Automatic and configured date parsing
  - Exact duplicate removal
  - Configurable missing-data imputation (`mean`, `median`, `mode`, `zero`, `ffill`, `unknown`, `drop`) with per-column overrides
  - Outlier detection (`iqr`, `zscore`) with `clip`, `flag`, or `remove` actions
- **Statistical Metrics Engine**: Computes descriptive statistics, percentiles, IQR, skewness, kurtosis, coefficient of variation, categorical breakdowns, Pearson correlation matrices, group-by aggregations, and resampled time-series trends using Pandas and NumPy.
- **Exploratory Visual Charts**: Automatically generates high-resolution Matplotlib PNG charts (`missing_data_audit.png`, `numeric_distributions.png`, `outlier_boxplots.png`, `correlation_heatmap.png`, `categorical_breakdown.png`, `time_series_trends.png`).
- **Exports & Reporting**: Outputs cleaned datasets (`csv`, `xlsx`, `json`), machine-readable `metrics.json`, executive `summary_report.md`, and run manifests (`pipeline_manifest.json`).
- **Scheduled Automation Pipelines**: Built-in `interval` and `daily` scheduler with persistent execution history (`schedule_history.jsonl`).

## Project Structure

```text
python-data-automation-tool/
├── config/
│   └── pipeline_config.yaml      # YAML/JSON pipeline & schedule configuration
├── data/
│   └── raw/                      # Sample messy e-commerce CSV, XLSX, JSON files
├── scripts/
│   └── generate_sample_data.py   # Sample dataset generator
├── src/
│   └── data_automation/
│       ├── analytics.py          # Pandas/NumPy statistical metrics
│       ├── cleaning.py           # Deduplication, imputation, outlier handling
│       ├── cli.py                # CLI entry point
│       ├── config.py             # YAML/JSON config schema & validation
│       ├── ingestion.py          # CSV, Excel, JSON ingestion
│       ├── pipeline.py           # End-to-end orchestrator
│       ├── reporting.py          # Cleaned exports, JSON & Markdown reports
│       ├── sample_data.py        # Reproducible messy e-commerce generator
│       ├── scheduler.py          # Interval & daily scheduled execution loop
│       └── visualization.py      # Matplotlib exploratory chart generator
└── tests/                        # Unit & integration test suite
```

## Quick Start

### 1. Create Virtual Environment & Install Dependencies

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install wheel
pip install --no-build-isolation --no-deps -e .
```

> You can also run any command directly via `python main.py <subcommand>` without installing the package.

### 2. Generate Sample E-Commerce Datasets

```powershell
python main.py generate-sample --output-dir data/raw --rows 500
```

### 3. Run the Pipeline Once

```powershell
python main.py run --config config/pipeline_config.yaml
```

Outputs are saved under `outputs/runs/<run_id>/` with cleaned datasets, `metrics.json`, `summary_report.md`, `index.html` (website dashboard), and `charts/*.png`. The latest website dashboard is also written to `outputs/index.html`.

### 4. View the Website Dashboard

Open `outputs/index.html` directly in your browser, or start the local web server:

```powershell
python main.py serve --output outputs --port 8050 --open
```

### 5. Run on an Automated Schedule

```powershell
# Run every hour (configured in config/pipeline_config.yaml)
python main.py schedule --config config/pipeline_config.yaml

# Demo: run every 10 seconds for 3 runs
python main.py schedule --config config/pipeline_config.yaml --interval-seconds 10 --max-runs 3

# Daily scheduled run at 02:00
python main.py schedule --config config/pipeline_config.yaml --daily 02:00
```

### 5. Inspect a Single Dataset or Validate Config

```powershell
python main.py inspect --input data/raw/ecommerce_sales_2026.csv
python main.py validate-config --config config/pipeline_config.yaml
```

## Running Tests

```powershell
pytest -v
```
