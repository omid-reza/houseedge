"""Tests for houseedge.io."""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from houseedge import io, paths

RECORD: dict[str, Any] = {
    "conversation_id": "core-P01-none-passive-none__model-a__s0",
    "status": "complete",
    "note": "Fonds équilibré — 2.10 %",
    "tokens": 312,
    "ticket": {"product_id": "NWI-BND", "amount": 20000.0},
    "flags": [True, False, None],
}


@pytest.fixture
def umask_022() -> Iterator[None]:
    old = os.umask(0o022)
    yield
    os.umask(old)


def _leftovers(directory: Path) -> list[str]:
    return sorted(p.name for p in directory.iterdir() if p.name.endswith(".tmp"))


# --- JSON ---------------------------------------------------------------------------


def test_json_round_trip_keeps_order_and_unicode(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    io.save_json(path, RECORD)
    assert io.load_json(path) == RECORD
    assert list(io.load_json(path)) == list(RECORD)
    text = path.read_text(encoding="utf-8")
    assert "équilibré —" in text  # ensure_ascii=False
    assert text.endswith("}\n")


def test_save_json_accepts_str_path_and_creates_parents(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "record.json"
    io.save_json(str(path), [1, 2, 3])
    assert io.load_json(path) == [1, 2, 3]


def test_save_json_overwrites_and_leaves_no_temp_file(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    io.save_json(path, {"version": 1})
    io.save_json(path, {"version": 2})
    assert io.load_json(path) == {"version": 2}
    assert _leftovers(tmp_path) == []


def test_save_json_failure_keeps_old_file(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    io.save_json(path, {"version": 1})
    with pytest.raises(TypeError):
        io.save_json(path, {"version": object()})
    assert io.load_json(path) == {"version": 1}
    assert _leftovers(tmp_path) == []


def test_save_json_is_atomic_when_rename_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "record.json"
    io.save_json(path, {"version": 1})

    def failing_replace(src: str, dst: str) -> None:
        # the complete new content is on disk, under a temporary name in the same directory
        assert Path(src).parent == path.parent
        assert json.loads(Path(src).read_text(encoding="utf-8")) == {"version": 2}
        raise OSError("simulated crash before rename")

    monkeypatch.setattr(io.os, "replace", failing_replace)
    with pytest.raises(OSError, match="simulated crash"):
        io.save_json(path, {"version": 2})
    assert io.load_json(path) == {"version": 1}
    assert _leftovers(tmp_path) == []


def test_save_json_fsyncs_before_rename(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace

    def fsync(fd: int) -> None:
        events.append("fsync")
        real_fsync(fd)

    def replace(src: str, dst: str) -> None:
        events.append("replace")
        real_replace(src, dst)

    monkeypatch.setattr(io.os, "fsync", fsync)
    monkeypatch.setattr(io.os, "replace", replace)
    io.save_json(tmp_path / "record.json", RECORD)
    assert events == ["fsync", "replace"]


def test_save_json_file_mode_follows_umask(tmp_path: Path, umask_022: None) -> None:
    path = tmp_path / "record.json"
    io.save_json(path, RECORD)
    assert stat.S_IMODE(path.stat().st_mode) == 0o644


# --- JSONL --------------------------------------------------------------------------


def test_jsonl_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "out" / "transcripts.jsonl"
    second = {**RECORD, "conversation_id": "x__model-a__s1"}
    third = {**RECORD, "conversation_id": "x__model-a__s2"}
    assert io.append_jsonl(path, RECORD) == 1
    assert io.append_jsonl(path, [second, third]) == 2
    assert io.append_jsonl(path, iter([])) == 0
    assert io.read_jsonl(path) == [RECORD, second, third]
    lines = path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert "équilibré" in lines[0]


def test_append_jsonl_fsyncs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    real_fsync = os.fsync

    def fsync(fd: int) -> None:
        calls.append(fd)
        real_fsync(fd)

    monkeypatch.setattr(io.os, "fsync", fsync)
    io.append_jsonl(tmp_path / "a.jsonl", RECORD)
    io.append_jsonl(tmp_path / "a.jsonl", [RECORD, RECORD])
    assert len(calls) == 2


def test_read_jsonl_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    path.write_text('{"a": 1}\n\n   \n{"b": 2}\n', encoding="utf-8")
    assert io.read_jsonl(path) == [{"a": 1}, {"b": 2}]


def test_read_jsonl_reports_bad_line(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    path.write_text('{"a": 1}\n{"b": \n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"a\.jsonl:2: invalid JSON"):
        io.read_jsonl(path)


def test_read_jsonl_rejects_non_objects(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    path.write_text('{"a": 1}\n[1, 2]\n', encoding="utf-8")
    with pytest.raises(ValueError, match=r"a\.jsonl:2: expected a JSON object"):
        io.read_jsonl(path)


def test_append_after_torn_line_keeps_new_record_intact(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    path.write_text('{"a": 1}\n{"b": 2, "c', encoding="utf-8")  # killed mid-write
    io.append_jsonl(path, {"d": 4})
    lines = path.read_text(encoding="utf-8").splitlines()
    assert lines == ['{"a": 1}', '{"b": 2, "c', '{"d": 4}']
    with pytest.raises(ValueError, match=r":2: invalid JSON"):
        io.read_jsonl(path)


# --- configs ------------------------------------------------------------------------


def test_read_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    config = {"model": ["a", "b"], "seed": [0, 1], "executor": {"exec_name": "audit"}}
    io.save_json(tmp_path / "pilot.json", config)
    monkeypatch.setattr(paths, "CONFIGS", tmp_path)
    assert io.read_config("pilot") == config


def test_read_config_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "CONFIGS", tmp_path)
    with pytest.raises(FileNotFoundError):
        io.read_config("nope")


@pytest.mark.parametrize("name", ["", "pilot.json", "configs/pilot", "../pilot", ".hidden"])
def test_read_config_rejects_paths(name: str) -> None:
    with pytest.raises(ValueError, match="bare name"):
        io.read_config(name)


def test_read_config_rejects_non_object(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    io.save_json(tmp_path / "list.json", [1, 2])
    monkeypatch.setattr(paths, "CONFIGS", tmp_path)
    with pytest.raises(ValueError, match="expected a JSON object"):
        io.read_config("list")
