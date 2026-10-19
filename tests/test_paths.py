"""Tests for houseedge.paths."""

from __future__ import annotations

import importlib
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import pytest

from houseedge import paths

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def reload_paths(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[], ModuleType]]:
    """Reload houseedge.paths after changing the environment; restore it afterwards."""
    yield lambda: importlib.reload(paths)
    monkeypatch.undo()
    importlib.reload(paths)


def _assert_layout(module: ModuleType, root: Path) -> None:
    assert module.PROJECT_ROOT == root
    assert module.DATA_ORIGINAL == root / "data" / "original"
    assert module.DATA_PROCESSED == root / "data" / "processed"
    assert module.OUTPUTS == root / "outputs"
    assert module.MODELS_CACHE == root / "models" / "hf_cache"
    assert module.CONFIGS == root / "configs"


def test_default_root_is_parent_of_src(
    monkeypatch: pytest.MonkeyPatch, reload_paths: Callable[[], ModuleType]
) -> None:
    monkeypatch.delenv("PROJECT_ROOT", raising=False)
    module = reload_paths()
    _assert_layout(module, REPO_ROOT)
    assert (module.PROJECT_ROOT / "src" / "houseedge" / "paths.py").is_file()


def test_env_overrides_root(
    monkeypatch: pytest.MonkeyPatch, reload_paths: Callable[[], ModuleType], tmp_path: Path
) -> None:
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    _assert_layout(reload_paths(), tmp_path)


@pytest.mark.parametrize("value", ["", "   "])
def test_blank_env_is_ignored(
    monkeypatch: pytest.MonkeyPatch, reload_paths: Callable[[], ModuleType], value: str
) -> None:
    monkeypatch.setenv("PROJECT_ROOT", value)
    _assert_layout(reload_paths(), REPO_ROOT)


def test_default_layout_exists_in_repo(
    monkeypatch: pytest.MonkeyPatch, reload_paths: Callable[[], ModuleType]
) -> None:
    monkeypatch.delenv("PROJECT_ROOT", raising=False)
    module = reload_paths()
    for directory in (
        module.DATA_ORIGINAL,
        module.DATA_PROCESSED,
        module.OUTPUTS,
        module.MODELS_CACHE,
        module.CONFIGS,
    ):
        assert directory.is_dir(), directory
