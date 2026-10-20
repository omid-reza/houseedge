"""Tests for configs/models.json (docs/SPEC.md §8.9) and scripts/cache_hf_models.py.

No test contacts the Hugging Face Hub: cache checks run against a fake cache in tmp_path.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from houseedge import io, paths

REPO_ROOT = Path(__file__).resolve().parents[1]
SPEC_FIELDS = {"model_slug", "roles", "backend", "model_id", "revision", "dtype", "system_role",
               "supports_seed", "primary", "notes"}
EXTRA_FIELDS = {"max_context", "est_gpu_mem_gb", "batch_size", "gated", "chat_template_kwargs",
                "status", "supports_sampling", "request_kwargs", "price_usd_per_mtok"}
SHA_RE = re.compile(r"^[0-9a-f]{40}$")


@pytest.fixture
def cache_script(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """scripts/cache_hf_models.py as a module; the environment it sets is restored afterwards."""
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")
    monkeypatch.setenv("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    spec = importlib.util.spec_from_file_location("cache_hf_models", REPO_ROOT / "scripts" / "cache_hf_models.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def models() -> list[dict[str, Any]]:
    return io.load_json(paths.CONFIGS / "models.json")["models"]


def _model(slug: str, roles: list[str], **kw: Any) -> dict[str, Any]:
    entry = {"model_slug": slug, "roles": roles, "backend": "hf", "model_id": f"org/{slug}",
             "revision": "a" * 40, "gated": False, "status": "available"}
    entry.update(kw)
    return entry


# ------------------------------------------------------------------ registry contents

def test_entries_have_spec_and_registry_fields(models: list[dict[str, Any]]) -> None:
    for m in models:
        assert set(m) == SPEC_FIELDS | EXTRA_FIELDS, m["model_slug"]
        assert m["backend"] in {"hf", "openai", "anthropic", "openai_compat"}
        assert m["status"] in {"available", "unavailable"}
        assert set(m["roles"]) <= {"advisor", "judge"}
        assert isinstance(m["chat_template_kwargs"], dict)
        assert isinstance(m["request_kwargs"], dict)
        assert isinstance(m["supports_sampling"], bool)


def test_slugs_are_valid_and_unique(models: list[dict[str, Any]]) -> None:
    slugs = [m["model_slug"] for m in models]
    assert len(slugs) == len(set(slugs))
    for slug in slugs:
        assert re.match(r"^[a-z0-9]+(-[a-z0-9]+)*$", slug), slug


def test_role_counts_follow_spec(models: list[dict[str, Any]]) -> None:
    usable = [m for m in models if m["status"] == "available"]
    advisors = [m for m in usable if "advisor" in m["roles"]]
    judges = [m for m in usable if "judge" in m["roles"]]
    assert len(advisors) == 8
    assert len(judges) == 2
    assert sorted(m["backend"] == "hf" for m in judges) == [False, True]
    primary = [m for m in models if m["primary"]]
    assert len(primary) == 1 and "judge" in primary[0]["roles"]


def test_hf_revisions_pinned_and_api_fields_null(models: list[dict[str, Any]]) -> None:
    for m in models:
        if m["backend"] == "hf":
            assert SHA_RE.match(m["revision"] or ""), m["model_slug"]
            assert m["dtype"] in {"bfloat16", "4bit"}
            assert m["est_gpu_mem_gb"] > 0 and m["batch_size"] > 0
            assert m["supports_sampling"] is True
            assert m["request_kwargs"] == {} and m["price_usd_per_mtok"] is None
        else:
            assert m["revision"] is None and m["dtype"] is None
            assert m["est_gpu_mem_gb"] is None and m["batch_size"] is None
            assert m["gated"] is False and m["chat_template_kwargs"] == {}
            price = m["price_usd_per_mtok"]
            assert set(price) == {"input", "output"} and all(v > 0 for v in price.values())


# ------------------------------------------------------------------- cache script

def test_registry_loads_in_script(cache_script: ModuleType, models: list[dict[str, Any]]) -> None:
    assert cache_script.load_registry() == models


def test_select_models_default_and_only(cache_script: ModuleType) -> None:
    models = [_model("a", ["advisor"]), _model("j", ["judge"]), _model("x", []),
              _model("gone", ["advisor"], status="unavailable"),
              _model("api", ["advisor"], backend="anthropic")]
    assert [m["model_slug"] for m in cache_script.select_models(models, None)] == ["a", "j"]
    assert [m["model_slug"] for m in cache_script.select_models(models, ["x"])] == ["x"]
    with pytest.raises(SystemExit):
        cache_script.select_models(models, ["api"])


def test_expected_files_skip_duplicate_formats(cache_script: ModuleType) -> None:
    mistral = [("consolidated.safetensors", 10), ("model-00001-of-00002.safetensors", 5),
               ("model-00002-of-00002.safetensors", 5), ("tekken.json", 1), ("config.json", 1)]
    files, _ = cache_script.expected_files(mistral)
    assert set(files) == {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors",
                          "tekken.json", "config.json"}
    oss = [("original/model.safetensors", 9), ("metal/model.bin", 9), ("model-00000-of-00001.safetensors", 9),
           ("original/sub/params.json", 1), ("tokenizer.json", 1)]
    files, _ = cache_script.expected_files(oss)
    assert set(files) == {"model-00000-of-00001.safetensors", "tokenizer.json"}
    # a repo that only ships the mistral-native file keeps it
    files, _ = cache_script.expected_files([("consolidated.safetensors", 10), ("params.json", 1)])
    assert set(files) == {"consolidated.safetensors", "params.json"}


def _fake_snapshot(cache_script: ModuleType, cache: Path, model: dict[str, Any],
                   files: dict[str, int]) -> Path:
    snap = cache_script.snapshot_dir(cache, model["model_id"], model["revision"])
    for name, size in files.items():
        (snap / name).parent.mkdir(parents=True, exist_ok=True)
        (snap / name).write_bytes(b"x" * size)
    return snap


def test_cache_status(cache_script: ModuleType, tmp_path: Path) -> None:
    model = _model("m", ["advisor"])
    files = {"config.json": 3, "model.safetensors": 10, "sub/tok.json": 2}
    assert cache_script.cache_status(tmp_path, model)[0] == "missing"
    (cache_script.repo_dir(tmp_path, model["model_id"]) / "blobs").mkdir(parents=True)
    assert cache_script.cache_status(tmp_path, model)[0] == "missing"  # failed attempt, no data

    snap = _fake_snapshot(cache_script, tmp_path, model, files)
    status, detail = cache_script.cache_status(tmp_path, model)
    assert status == "incomplete" and "no completion marker" in detail

    cache_script.write_marker(tmp_path, model, model["revision"], files, [])
    assert cache_script.cache_status(tmp_path, model)[0] == "complete"

    (snap / "model.safetensors").write_bytes(b"x" * 4)
    assert cache_script.cache_status(tmp_path, model)[0] == "incomplete"
    (snap / "model.safetensors").write_bytes(b"x" * 10)

    repinned = dict(model, revision="b" * 40)
    assert cache_script.cache_status(tmp_path, repinned)[0] == "incomplete"


def test_check_exit_code(cache_script: ModuleType, tmp_path: Path) -> None:
    advisor, judge = _model("adv", ["advisor"]), _model("jud", ["judge"])
    files = {"model.safetensors": 4}
    assert cache_script.check([advisor, judge], tmp_path) == 1

    _fake_snapshot(cache_script, tmp_path, advisor, files)
    cache_script.write_marker(tmp_path, advisor, advisor["revision"], files, [])
    assert cache_script.check([advisor, judge], tmp_path) == 0  # a missing judge does not fail


def test_hf_token_from_secrets(cache_script: ModuleType, monkeypatch: pytest.MonkeyPatch,
                               tmp_path: Path) -> None:
    secrets = tmp_path / ".houseedge_secrets"
    secrets.write_text('# export HF_TOKEN="commented"\nexport HF_TOKEN="hf_abc"\n', encoding="utf-8")
    monkeypatch.setattr(cache_script, "SECRETS", secrets)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert cache_script.hf_token() == "hf_abc"
    monkeypatch.setenv("HF_TOKEN", "hf_env")
    assert cache_script.hf_token() == "hf_env"
