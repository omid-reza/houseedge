#!/usr/bin/env python3
"""Cache the Hugging Face weights listed in configs/models.json into models/hf_cache/.

Every backend=hf model with status available whose roles intersect {advisor, judge,
checker} is downloaded at its pinned revision into the project cache (paths.MODELS_CACHE,
which scripts/cluster_env.sh exports as HF_HUB_CACHE). --only selects models by slug
instead, whatever their roles. Files transformers never needs are skipped (IGNORE_PATTERNS,
plus mistral-native consolidated*.safetensors and pytorch *.bin when HF safetensors exist).

A model is complete when every expected file is in its snapshot with the size the Hub
reports; the download then writes a marker models/hf_cache/.houseedge/<slug>.json with that
file list. Complete models are skipped without contacting the Hub, so re-running is cheap.

Gated repos (Llama, Gemma) need the licence accepted on huggingface.co and HF_TOKEN in the
environment or in $HOME/.houseedge_secrets (docs/houseedge_secrets.example).

Downloads use one worker and plain HTTP (HF_HUB_DISABLE_XET=1), as the Alliance Hugging
Face docs ask. They need internet: run them through jobs/02_cache_models.sbatch.

Usage:
    python scripts/cache_hf_models.py --dry-run     # sizes and access, no download
    python scripts/cache_hf_models.py [--only SLUG]  # download
    python scripts/cache_hf_models.py --check       # offline report; exit 1 if an advisor is missing
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Read at huggingface_hub import. hf_xet fails on Alliance systems (Alliance Huggingface
# docs); progress bars only clutter the log when output is not a terminal.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
if not sys.stderr.isatty():
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

from houseedge import io, paths  # noqa: E402

REGISTRY = paths.CONFIGS / "models.json"
CACHE_ROLES = {"advisor", "judge", "checker"}
SLUG_RE = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
SECRETS = Path.home() / ".houseedge_secrets"
MARKER_DIR_NAME = ".houseedge"
# Alternative checkpoint formats in the repos that transformers does not load
IGNORE_PATTERNS = ["original/*", "metal/*", "*.pth", "*.pt", "*.gguf", "*.onnx", "*.h5",
                   "*.msgpack", "*.ot", "*.tflite", "*.mlmodel", "flax_model*", "tf_model*"]
GB = 1e9


# ---------------------------------------------------------------------------- registry

def load_registry(path: Path = REGISTRY) -> list[dict[str, Any]]:
    """Read the model entries of configs/models.json and check the fields this script uses."""
    models = io.load_json(path)["models"]
    seen: set[str] = set()
    for m in models:
        slug = m["model_slug"]
        if not SLUG_RE.match(slug):
            raise ValueError(f"{path}: invalid model_slug {slug!r}")
        if slug in seen:
            raise ValueError(f"{path}: duplicate model_slug {slug!r}")
        seen.add(slug)
        if not set(m["roles"]) <= CACHE_ROLES:
            raise ValueError(f"{path}: {slug}: unknown roles {sorted(set(m['roles']) - CACHE_ROLES)}")
    return models


def select_models(models: list[dict[str, Any]], only: list[str] | None) -> list[dict[str, Any]]:
    """The hf models to cache: those named by --only, else the available ones with a cache role."""
    hf = [m for m in models if m["backend"] == "hf"]
    if only:
        by_slug = {m["model_slug"]: m for m in hf}
        unknown = [s for s in only if s not in by_slug]
        if unknown:
            raise SystemExit(f"--only: not an hf model in {REGISTRY.name}: {', '.join(unknown)} "
                             f"(hf slugs: {', '.join(by_slug)})")
        return [by_slug[s] for s in only]
    return [m for m in hf if m.get("status", "available") != "unavailable"
            and CACHE_ROLES & set(m["roles"])]


# ---------------------------------------------------------------------- cache layout

def repo_dir(cache_dir: Path, repo_id: str) -> Path:
    """The directory of model repo `repo_id` in a Hugging Face hub cache."""
    return cache_dir / ("models--" + repo_id.replace("/", "--"))


def snapshot_dir(cache_dir: Path, repo_id: str, revision: str) -> Path:
    """The snapshot directory of `repo_id` at commit `revision` in a Hugging Face hub cache."""
    return repo_dir(cache_dir, repo_id) / "snapshots" / revision


def marker_path(cache_dir: Path, slug: str) -> Path:
    return cache_dir / MARKER_DIR_NAME / f"{slug}.json"


def ignore_patterns_for(filenames: list[str]) -> list[str]:
    """IGNORE_PATTERNS, plus duplicate weight formats that the repo also has as HF safetensors."""
    patterns = list(IGNORE_PATTERNS)
    safetensors = [f for f in filenames if f.endswith(".safetensors")]
    if any(not Path(f).name.startswith("consolidated") for f in safetensors):
        patterns.append("consolidated*.safetensors")
    if safetensors:
        patterns.append("*.bin")
    return patterns


def expected_files(siblings: list[tuple[str, int]]) -> tuple[dict[str, int], list[str]]:
    """Files to download from a repo listing of (name, size), and the ignore patterns used."""
    from huggingface_hub.utils import filter_repo_objects

    patterns = ignore_patterns_for([name for name, _ in siblings])
    kept = filter_repo_objects(siblings, ignore_patterns=patterns, key=lambda s: s[0])
    return {name: size for name, size in kept}, patterns


def missing_files(snapshot: Path, files: dict[str, int]) -> list[str]:
    """Expected files absent from `snapshot` or with a different size (symlinks are followed)."""
    bad = []
    for name, size in files.items():
        p = snapshot / name
        if not p.is_file() or p.stat().st_size != size:
            bad.append(name)
    return bad


def cache_status(cache_dir: Path, model: dict[str, Any]) -> tuple[str, str]:
    """Offline status of one model: ("complete" | "incomplete" | "missing", detail)."""
    marker_file = marker_path(cache_dir, model["model_slug"])
    if marker_file.is_file():
        marker = io.load_json(marker_file)
        if marker.get("model_id") != model["model_id"] or (
                model["revision"] and marker.get("revision") != model["revision"]):
            return "incomplete", (f"marker is for {marker.get('model_id')}@{marker.get('revision')}, "
                                  f"registry pins {model['model_id']}@{model['revision']}")
        snapshot = snapshot_dir(cache_dir, marker["model_id"], marker["revision"])
        bad = missing_files(snapshot, marker["files"])
        if bad:
            return "incomplete", f"{len(bad)} of {len(marker['files'])} files missing or truncated, e.g. {bad[0]}"
        return "complete", f"{marker['total_bytes'] / GB:.2f} GB, {len(marker['files'])} files, rev {marker['revision'][:8]}"
    # A failed attempt (e.g. a gated repo without access) can leave an empty repo directory,
    # or one holding only the README and licence, which gated repos serve to anyone
    repo = repo_dir(cache_dir, model["model_id"])
    partial = sum(p.stat().st_size for p in repo.rglob("*") if p.is_file() and not p.is_symlink()) \
        if repo.is_dir() else 0
    if partial:
        return "incomplete", f"no completion marker; {format_bytes(partial)} on disk"
    return "missing", "not downloaded"


def format_bytes(n: float) -> str:
    """Decimal units, as the Hub reports sizes: GB from 1e9 bytes, else MB or KB."""
    for unit, scale in (("GB", 1e9), ("MB", 1e6)):
        if n >= scale:
            return f"{n / scale:.2f} {unit}"
    return f"{n / 1e3:.1f} KB"


def write_marker(cache_dir: Path, model: dict[str, Any], revision: str,
                 files: dict[str, int], patterns: list[str]) -> None:
    io.save_json(marker_path(cache_dir, model["model_slug"]), {
        "model_slug": model["model_slug"],
        "model_id": model["model_id"],
        "revision": revision,
        "total_bytes": sum(files.values()),
        "ignore_patterns": patterns,
        "completed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "files": files,
    })


# ------------------------------------------------------------------------------- hub

def hf_token() -> str | None:
    """HF_TOKEN from the environment, else from an `export HF_TOKEN=...` line in $HOME/.houseedge_secrets.

    None lets huggingface_hub fall back to a token saved by `hf auth login`.
    """
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    if SECRETS.is_file():
        for line in SECRETS.read_text(encoding="utf-8").splitlines():
            m = re.match(r"^\s*(?:export\s+)?HF_TOKEN=(.*)$", line)
            if m:
                value = m.group(1).strip().strip("'\"")
                if value:
                    return value
    return None


def remote_listing(model: dict[str, Any], token: str | None) -> tuple[str, dict[str, int], list[str]]:
    """Resolved revision, expected files {name: size} and ignore patterns of a model on the Hub."""
    from huggingface_hub import HfApi

    info = HfApi().model_info(model["model_id"], revision=model["revision"] or None,
                              files_metadata=True, token=token)
    siblings = [(s.rfilename, s.size or 0) for s in info.siblings or []]
    files, patterns = expected_files(siblings)
    return info.sha, files, patterns


def access(model: dict[str, Any], token: str | None) -> str:
    """'ok', or why the files of a gated repo cannot be downloaded."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import GatedRepoError

    if not model["gated"]:
        return "ok"
    try:
        HfApi().auth_check(model["model_id"], token=token)
    except GatedRepoError:
        if token is None:
            return "no HF_TOKEN (gated)"
        return f"licence not accepted for this token: https://huggingface.co/{model['model_id']}"
    return "ok"


def require_online() -> None:
    if os.environ.get("HF_HUB_OFFLINE", "0").strip().lower() not in ("", "0", "false", "no", "off"):
        raise SystemExit("HF_HUB_OFFLINE is set (scripts/cluster_env.sh sets it); downloads need "
                         "HF_HUB_OFFLINE=0 (jobs/02_cache_models.sbatch sets it). --check works offline.")


# --------------------------------------------------------------------------- actions

def dry_run(models: list[dict[str, Any]], cache_dir: Path, token: str | None) -> int:
    """Print what a download would fetch, with sizes, and whether gated repos are accessible."""
    from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError

    print(f"Cache: {cache_dir}\nHF_TOKEN: {'set' if token else 'not set'}\n")
    total = todo = 0.0
    problems = 0
    for m in models:
        status, detail = cache_status(cache_dir, m)
        try:
            revision, files, _ = remote_listing(m, token)
        except (RepositoryNotFoundError, RevisionNotFoundError) as e:
            print(f"{m['model_slug']:<16} {m['model_id']}: UNAVAILABLE ({type(e).__name__}); "
                  f"set status 'unavailable' in {REGISTRY.name}")
            problems += 1
            continue
        size = sum(files.values()) / GB
        total += size
        if status != "complete":
            todo += size
        acc = access(m, token)
        if acc != "ok" and status != "complete":
            problems += 1
        pin = revision[:8] if m["revision"] else f"{revision[:8]} (UNPINNED: registry revision is null)"
        print(f"{m['model_slug']:<16} {m['model_id']:<40} rev {pin}  {size:7.2f} GB  "
              f"{len(files):3d} files  roles={','.join(m['roles']) or '-'}  cache: {status}  access: {acc}")
    print(f"\nTotal {total:.2f} GB for {len(models)} models; {todo:.2f} GB still to download.")
    print("Check the scratch quota first: diskusage_report")
    return 1 if problems else 0


def download(models: list[dict[str, Any]], cache_dir: Path, token: str | None) -> int:
    """Download every incomplete model; return the number that failed."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError

    failed = []
    for m in models:
        slug = m["model_slug"]
        status, detail = cache_status(cache_dir, m)
        if status == "complete":
            print(f"[{slug}] complete ({detail}), skipping")
            continue
        try:
            revision, files, patterns = remote_listing(m, token)
            print(f"[{slug}] {m['model_id']}@{revision[:8]}: {sum(files.values()) / GB:.2f} GB, "
                  f"{len(files)} files; cache: {status} ({detail})", flush=True)
            snapshot_download(m["model_id"], revision=revision, cache_dir=cache_dir,
                              ignore_patterns=patterns, token=token, max_workers=1)
        except GatedRepoError:
            print(f"[{slug}] FAILED: gated repo. Accept the licence at https://huggingface.co/{m['model_id']} "
                  f"and put HF_TOKEN in {SECRETS}", file=sys.stderr)
            failed.append(slug)
            continue
        except Exception as e:  # report and carry on with the other models
            print(f"[{slug}] FAILED: {type(e).__name__}: {e}", file=sys.stderr)
            failed.append(slug)
            continue
        bad = missing_files(snapshot_dir(cache_dir, m["model_id"], revision), files)
        if bad:
            print(f"[{slug}] FAILED: {len(bad)} files missing or truncated after download, e.g. {bad[0]}",
                  file=sys.stderr)
            failed.append(slug)
            continue
        write_marker(cache_dir, m, revision, files, patterns)
        print(f"[{slug}] done", flush=True)
    if failed:
        print(f"\nFailed: {', '.join(failed)}", file=sys.stderr)
    return len(failed)


def check(models: list[dict[str, Any]], cache_dir: Path) -> int:
    """Offline completeness report; 1 if an advisor is not complete, else 0."""
    print(f"Cache: {cache_dir}")
    advisors_missing = []
    for m in models:
        status, detail = cache_status(cache_dir, m)
        roles = ",".join(m["roles"]) or "-"
        print(f"  {status.upper():<10} {m['model_slug']:<16} {m['model_id']:<40} roles={roles:<14} {detail}")
        if "advisor" in m["roles"] and status != "complete":
            advisors_missing.append(m["model_slug"])
    if advisors_missing:
        print(f"Advisors not cached: {', '.join(advisors_missing)}")
        return 1
    print("All advisors cached.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", action="append", metavar="SLUG",
                        help="cache only this model_slug (repeatable); ignores roles")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="print sizes and access, download nothing")
    mode.add_argument("--check", action="store_true", help="offline completeness report")
    args = parser.parse_args(argv)

    cache_dir = paths.MODELS_CACHE
    env_cache = os.environ.get("HF_HUB_CACHE")
    if env_cache and Path(env_cache).resolve() != cache_dir.resolve():
        print(f"warning: HF_HUB_CACHE={env_cache} differs from the project cache; using {cache_dir}",
              file=sys.stderr)
    models = select_models(load_registry(), args.only)

    if args.check:
        return check(models, cache_dir)
    require_online()
    token = hf_token()
    if args.dry_run:
        return dry_run(models, cache_dir, token)
    return 1 if download(models, cache_dir, token) else 0


if __name__ == "__main__":
    sys.exit(main())
