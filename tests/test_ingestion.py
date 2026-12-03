"""Tests for CSV, Excel, and JSON ingestion."""

import json
from pathlib import Path

import pandas as pd
import pytest

from data_automation.config import IngestionConfig
from data_automation.ingestion import ingest_datasets, load_dataset, resolve_input_paths


def test_ingest_csv_xlsx_and_json(tmp_path: Path) -> None:
    df = pd.DataFrame({"order_id": ["ORD-1", "ORD-2"], "amount": [10.5, 22.0]})

    csv_path = tmp_path / "sales.csv"
    xlsx_path = tmp_path / "returns.xlsx"
    json_path = tmp_path / "events.json"

    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False, engine="openpyxl")
    json_path.write_text(json.dumps({"events": [{"event_id": "E1", "value": 5}]}), encoding="utf-8")

    cfg = IngestionConfig(input_paths=[str(tmp_path)])
    datasets = ingest_datasets(cfg)

    formats = {ds.file_format for ds in datasets}
    assert formats == {"csv", "xlsx", "json"}
    assert all(ds.row_count >= 1 for ds in datasets)


def test_load_jsonl_and_glob(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "stream.jsonl"
    jsonl_path.write_text('{"id": 1, "x": 10}\n{"id": 2, "x": 20}\n', encoding="utf-8")

    paths = resolve_input_paths([str(tmp_path / "*.jsonl")])
    assert len(paths) == 1

    ds = load_dataset(paths[0])
    assert ds.row_count == 2
    assert ds.file_format == "json"


def test_missing_path_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        resolve_input_paths([str(tmp_path / "missing.csv")])
