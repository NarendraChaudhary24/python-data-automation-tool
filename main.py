"""Vercel WSGI entrypoint (`app`) + CLI entry point for local VS Code runs."""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from data_automation.cli import main  # noqa: E402
from web_app import app, application  # noqa: E402

__all__ = ["app", "application", "main"]

if __name__ == "__main__":
    raise SystemExit(main())
