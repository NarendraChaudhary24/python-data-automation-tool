"""Zero-dependency WSGI web application for Vercel and local browser serving."""

from __future__ import annotations

import json
import mimetypes
import os
import sys
import tempfile
import threading
from pathlib import Path
from typing import Callable, Iterable
from urllib.parse import unquote

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_automation.config import load_config  # noqa: E402
from data_automation.pipeline import DataAutomationPipeline  # noqa: E402

_PIPELINE_LOCK = threading.Lock()
_DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "pipeline_config.yaml"

_EXTRA_MIME_TYPES = {
    ".csv": "text/csv; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".png": "image/png",
    ".xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


def _resolve_output_root() -> Path:
    env_dir = os.environ.get("DATA_AUTOMATION_OUTPUT_DIR")
    if env_dir:
        return Path(env_dir).resolve()

    local_outputs = PROJECT_ROOT / "outputs"
    if (local_outputs / "index.html").exists():
        return local_outputs

    if os.environ.get("VERCEL"):
        return Path(tempfile.gettempdir()) / "data_automation_outputs"

    try:
        local_outputs.mkdir(parents=True, exist_ok=True)
        probe = local_outputs / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return local_outputs
    except OSError:
        return Path(tempfile.gettempdir()) / "data_automation_outputs"


def _ensure_dashboard_ready(force_run: bool = False) -> Path:
    out_root = _resolve_output_root()
    index_file = out_root / "index.html"
    if index_file.exists() and not force_run:
        return out_root

    with _PIPELINE_LOCK:
        if index_file.exists() and not force_run:
            return out_root
        config = load_config(_DEFAULT_CONFIG_PATH)
        config.output.output_dir = str(out_root)
        DataAutomationPipeline(config, base_dir=PROJECT_ROOT).run()
    return out_root


def _respond(
    start_response: Callable[..., object],
    status: str,
    body: bytes,
    content_type: str,
) -> list[bytes]:
    headers = [
        ("Content-Type", content_type),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
    ]
    start_response(status, headers)
    return [body]


def app(environ: dict[str, object], start_response: Callable[..., object]) -> Iterable[bytes]:
    """WSGI entrypoint exported for Vercel (`main:app`) and local WSGI servers."""
    method = str(environ.get("REQUEST_METHOD", "GET")).upper()
    raw_path = str(environ.get("PATH_INFO", "/"))
    clean_path = unquote(raw_path).lstrip("/")

    if clean_path == "api/health":
        out_root = _resolve_output_root()
        payload = json.dumps(
            {
                "status": "ok",
                "output_root": str(out_root),
                "dashboard_ready": (out_root / "index.html").exists(),
            }
        ).encode("utf-8")
        return _respond(start_response, "200 OK", payload, "application/json; charset=utf-8")

    if clean_path == "api/run" and method == "POST":
        out_root = _ensure_dashboard_ready(force_run=True)
        latest = out_root / "latest_run.json"
        body = latest.read_bytes() if latest.exists() else b'{"status":"success"}'
        return _respond(start_response, "200 OK", body, "application/json; charset=utf-8")

    if method not in {"GET", "HEAD"}:
        return _respond(start_response, "405 Method Not Allowed", b"Method Not Allowed", "text/plain; charset=utf-8")

    out_root = _ensure_dashboard_ready(force_run=False)
    rel_target = "index.html" if clean_path in {"", "index.html"} else clean_path

    try:
        resolved_root = out_root.resolve()
        target = (resolved_root / rel_target).resolve()
        target.relative_to(resolved_root)
    except ValueError:
        return _respond(start_response, "403 Forbidden", b"Forbidden", "text/plain; charset=utf-8")

    if target.is_dir():
        target = target / "index.html"

    if not target.is_file():
        return _respond(start_response, "404 Not Found", b"Not Found", "text/plain; charset=utf-8")

    ext = target.suffix.lower()
    content_type = _EXTRA_MIME_TYPES.get(ext) or mimetypes.guess_type(str(target))[0] or "application/octet-stream"
    body = b"" if method == "HEAD" else target.read_bytes()
    return _respond(start_response, "200 OK", body, content_type)


application = app
