"""Raw dataset ingestion supporting CSV, Excel (.xlsx/.xls), and JSON files."""

from __future__ import annotations

import glob
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from data_automation.config import IngestionConfig

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json", ".jsonl"}


@dataclass
class IngestedDataset:
    """Container holding a raw DataFrame and ingestion metadata."""

    name: str
    source_path: Path
    file_format: str
    dataframe: pd.DataFrame
    row_count: int
    column_count: int
    columns: list[str]
    dtypes: dict[str, str]
    memory_bytes: int
    ingested_at: str


def resolve_input_paths(input_paths: list[str], base_dir: Path | None = None) -> list[Path]:
    """Expand files, directories, and glob patterns into sorted unique supported paths."""
    resolved: list[Path] = []
    seen: set[Path] = set()

    for raw_entry in input_paths:
        entry_path = Path(raw_entry)
        if not entry_path.is_absolute() and base_dir is not None:
            candidate = base_dir / entry_path
        else:
            candidate = entry_path

        pattern_str = str(candidate)
        if glob.has_magic(pattern_str):
            matches = sorted(Path(p) for p in glob.glob(pattern_str, recursive=True))
        elif candidate.is_dir():
            matches = sorted(
                p for p in candidate.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            )
        elif candidate.exists():
            matches = [candidate]
        else:
            raise FileNotFoundError(f"Input path does not exist: {candidate}")

        for match in matches:
            if match.is_file():
                ext = match.suffix.lower()
                if ext not in SUPPORTED_EXTENSIONS:
                    raise ValueError(
                        f"Unsupported file format '{ext}' for {match}. "
                        f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
                    )
                canonical = match.resolve()
                if canonical not in seen:
                    seen.add(canonical)
                    resolved.append(canonical)

    if not resolved:
        raise FileNotFoundError(f"No supported dataset files found for inputs: {input_paths}")

    return resolved


def _read_json_dataframe(path: Path, encoding: str) -> pd.DataFrame:
    text = path.read_text(encoding=encoding).strip()
    if not text:
        return pd.DataFrame()

    if path.suffix.lower() == ".jsonl":
        return pd.read_json(path, lines=True, encoding=encoding)

    try:
        parsed: Any = json.loads(text)
    except json.JSONDecodeError:
        return pd.read_json(path, lines=True, encoding=encoding)

    if isinstance(parsed, list):
        return pd.json_normalize(parsed)
    if isinstance(parsed, dict):
        for key in ("records", "data", "items", "rows", "events"):
            if key in parsed and isinstance(parsed[key], list):
                return pd.json_normalize(parsed[key])
        return pd.json_normalize([parsed])

    raise ValueError(f"Unsupported JSON structure in {path}; expected array or object.")


def load_dataset(
    path: str | Path,
    excel_sheet: str | int = 0,
    encoding: str = "utf-8",
) -> IngestedDataset:
    """Read a single CSV, Excel, or JSON dataset into an IngestedDataset."""
    file_path = Path(path).resolve()
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file extension '{ext}' for {file_path}")

    if ext == ".csv":
        df = pd.read_csv(file_path, encoding=encoding)
        fmt = "csv"
    elif ext in {".xlsx", ".xls"}:
        df = pd.read_excel(file_path, sheet_name=excel_sheet)
        fmt = "xlsx"
    else:
        df = _read_json_dataframe(file_path, encoding=encoding)
        fmt = "json"

    return IngestedDataset(
        name=file_path.stem,
        source_path=file_path,
        file_format=fmt,
        dataframe=df,
        row_count=int(len(df)),
        column_count=int(len(df.columns)),
        columns=[str(c) for c in df.columns],
        dtypes={str(col): str(dtype) for col, dtype in df.dtypes.items()},
        memory_bytes=int(df.memory_usage(deep=True).sum()),
        ingested_at=datetime.now(timezone.utc).isoformat(),
    )


def ingest_datasets(
    config: IngestionConfig,
    base_dir: Path | None = None,
) -> list[IngestedDataset]:
    """Resolve and ingest all configured raw datasets."""
    paths = resolve_input_paths(config.input_paths, base_dir=base_dir)
    return [
        load_dataset(p, excel_sheet=config.excel_sheet, encoding=config.encoding)
        for p in paths
    ]
