"""JSON and JSONL helpers.

All JSON is UTF-8 with ensure_ascii=False and keeps the key order of the input
(docs/SPEC.md §8). save_json, save_text and save_bytes write atomically: they write a
temporary file in the target directory, fsync it and rename it over the target, so readers
see either the old file or the complete new one. append_jsonl flushes and fsyncs after
every call, so appended records survive a job that is killed later.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from houseedge import paths

PathLike = str | os.PathLike[str]


def load_json(path: PathLike) -> Any:
    """Read a JSON file."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(path: PathLike, obj: Any, *, indent: int | None = 2) -> None:
    """Write `obj` as JSON to `path` atomically, creating the parent directory."""
    text = json.dumps(obj, ensure_ascii=False, indent=indent) + "\n"
    _atomic_write(Path(path), text.encode("utf-8"))


def save_text(path: PathLike, text: str) -> None:
    """Write `text` (UTF-8) to `path` atomically, creating the parent directory."""
    _atomic_write(Path(path), text.encode("utf-8"))


def save_bytes(path: PathLike, data: bytes) -> None:
    """Write `data` to `path` atomically, creating the parent directory."""
    _atomic_write(Path(path), data)


def read_jsonl(path: PathLike) -> list[dict[str, Any]]:
    """Read a JSONL file of objects. Blank lines are skipped; any other line must parse."""
    records: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno}: invalid JSON: {e}") from e
            if not isinstance(record, dict):
                raise ValueError(f"{path}:{lineno}: expected a JSON object, got {type(record).__name__}")
            records.append(record)
    return records


def append_jsonl(path: PathLike, records: Mapping[str, Any] | Iterable[Mapping[str, Any]]) -> int:
    """Append one record (a mapping) or several to a JSONL file; return the number written.

    The parent directory is created if needed. If the file does not end with a newline
    (a write torn by a killed job), a newline is written first so the new records stay
    intact on their own lines; read_jsonl still reports the torn line.
    """
    path = Path(path)
    batch = [records] if isinstance(records, Mapping) else list(records)
    lines = "".join(json.dumps(dict(r), ensure_ascii=False) + "\n" for r in batch)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as f:
        if f.tell() > 0:
            f.seek(-1, os.SEEK_END)
            if f.read(1) != b"\n":
                lines = "\n" + lines
        f.write(lines.encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
    return len(batch)


def read_config(name: str) -> dict[str, Any]:
    """Read configs/<name>.json, e.g. read_config("pilot")."""
    if not name or Path(name).name != name or name.endswith(".json") or name.startswith("."):
        raise ValueError(f"config name must be a bare name such as 'pilot', got {name!r}")
    config = load_json(paths.CONFIGS / f"{name}.json")
    if not isinstance(config, dict):
        raise ValueError(f"configs/{name}.json: expected a JSON object")
    return config


def _atomic_write(path: Path, data: bytes) -> None:
    """Write `data` to a temporary file next to `path`, fsync it, then rename it to `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            # mkstemp creates the file with mode 0600; give it the usual umask-based mode
            os.fchmod(f.fileno(), 0o666 & ~_current_umask())
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except FileNotFoundError:
            pass
        raise


def _current_umask() -> int:
    mask = os.umask(0)
    os.umask(mask)
    return mask
