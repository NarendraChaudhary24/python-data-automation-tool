"""Tests for the Vercel / WSGI web_app entrypoint."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from wsgiref.util import setup_testing_defaults

import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import main as root_main  # noqa: E402


def _call_wsgi(app, method: str, path: str) -> tuple[str, dict[str, str], bytes]:
    environ: dict[str, object] = {}
    setup_testing_defaults(environ)
    environ["REQUEST_METHOD"] = method
    environ["PATH_INFO"] = path

    captured: dict[str, object] = {}

    def start_response(status: str, headers: list[tuple[str, str]]) -> None:
        captured["status"] = status
        captured["headers"] = {k.lower(): v for k, v in headers}

    body = b"".join(app(environ, start_response))
    return str(captured["status"]), dict(captured["headers"]), body  # type: ignore[arg-type]


def test_root_main_exports_vercel_app_and_serves_dashboard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert callable(root_main.app)
    assert root_main.application is root_main.app

    monkeypatch.setenv("DATA_AUTOMATION_OUTPUT_DIR", str(tmp_path))

    status, headers, body = _call_wsgi(root_main.app, "GET", "/")
    assert status == "200 OK"
    assert "text/html" in headers["content-type"]
    html_text = body.decode("utf-8")
    assert "ecommerce-analytics-pipeline" in html_text
    assert "#fff1f5" in html_text

    # Verify health endpoint
    h_status, _, h_body = _call_wsgi(root_main.app, "GET", "/api/health")
    assert h_status == "200 OK"
    health = json.loads(h_body.decode("utf-8"))
    assert health["status"] == "ok"
    assert health["dashboard_ready"] is True

    # Verify a chart image referenced in index.html is served as image/png
    match = re.search(r"src='([^']+\.png)'", html_text)
    assert match is not None
    chart_status, chart_headers, chart_bytes = _call_wsgi(root_main.app, "GET", "/" + match.group(1))
    assert chart_status == "200 OK"
    assert chart_headers["content-type"] == "image/png"
    assert chart_bytes.startswith(b"\x89PNG")

    # Verify path traversal is blocked
    bad_status, _, _ = _call_wsgi(root_main.app, "GET", "/../config/pipeline_config.yaml")
    assert bad_status in {"403 Forbidden", "404 Not Found"}
