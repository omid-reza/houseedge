"""Structured logging to stderr.

Each record is one line of key=value pairs: time, level, logger, the Slurm job and array
ids when they are set, the message, then any fields passed with `extra`. Values with
spaces, quotes or `=` are JSON-quoted. Tracebacks follow on the next lines.

    log = get_logger(__name__)
    log.info("transcript written", extra={"n_complete": 144})

    ts=2026-10-18T20:31:02-04:00 level=INFO logger=houseedge.audit slurm_job_id=24528431
    slurm_array_job_id=24528423 slurm_array_task_id=8 msg="transcript written" n_complete=144
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from typing import Any

BASE_LOGGER = "houseedge"

# (field name, environment variable), in output order
SLURM_FIELDS: tuple[tuple[str, str], ...] = (
    ("slurm_job_id", "SLURM_JOB_ID"),
    ("slurm_array_job_id", "SLURM_ARRAY_JOB_ID"),
    ("slurm_array_task_id", "SLURM_ARRAY_TASK_ID"),
)

# Attributes every LogRecord has; anything else on a record came from `extra`
_RECORD_ATTRS = set(vars(logging.LogRecord("", 0, "", 0, "", None, None))) | {"message", "asctime"}


def slurm_ids() -> dict[str, str]:
    """The Slurm job and array ids of this process, for the variables that are set."""
    return {field: os.environ[var] for field, var in SLURM_FIELDS if os.environ.get(var)}


class StructuredFormatter(logging.Formatter):
    """Format a record as one line of key=value pairs (see the module docstring)."""

    def format(self, record: logging.LogRecord) -> str:
        fields: dict[str, Any] = {
            "ts": datetime.fromtimestamp(record.created).astimezone().isoformat(timespec="seconds"),
            "level": record.levelname,
            "logger": record.name,
            **slurm_ids(),
            "msg": record.getMessage(),
        }
        fields.update(
            (key, value)
            for key, value in vars(record).items()
            if key not in _RECORD_ATTRS and not key.startswith("_")
        )
        line = " ".join(f"{key}={_format_value(value)}" for key, value in fields.items())
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        if record.stack_info:
            line += "\n" + self.formatStack(record.stack_info)
        return line


class _StderrHandler(logging.StreamHandler):
    """The package's stderr handler (a distinct class, so it is attached only once)."""


def get_logger(name: str = BASE_LOGGER, level: int | str | None = None) -> logging.Logger:
    """Return the logger `name`, placed under `houseedge`, writing structured lines to stderr.

    `audit` and `houseedge.audit` name the same logger. The stderr handler is attached
    once, to the `houseedge` logger, which does not propagate to the root logger. `level`,
    when given, sets the level of the `houseedge` logger (default INFO), so it applies to
    the whole package.
    """
    base = logging.getLogger(BASE_LOGGER)
    if not any(isinstance(h, _StderrHandler) for h in base.handlers):
        handler = _StderrHandler(sys.stderr)
        handler.setFormatter(StructuredFormatter())
        base.addHandler(handler)
        base.propagate = False
        if level is None:
            base.setLevel(logging.INFO)
    if level is not None:
        base.setLevel(level)
    if name != BASE_LOGGER and not name.startswith(BASE_LOGGER + "."):
        name = f"{BASE_LOGGER}.{name}"
    return logging.getLogger(name)


def _format_value(value: Any) -> str:
    text = str(value)
    if text and not any(c in text for c in ' ="\\\n\r\t'):
        return text
    return json.dumps(text, ensure_ascii=False)
