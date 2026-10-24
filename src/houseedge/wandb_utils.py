"""Weights & Biases logging that never fails a job.

    wandb_utils.init_run("pilot", "pilot", "pilot__pilot__qwen3-8b__s0", config, ["pilot", "qwen3-8b"],
                         job_type="audit", versions={"prompt_version": "0123456789ab"})
    wandb_utils.log_summary({"n_complete": 20})
    wandb_utils.log_table("parse_status", df)
    wandb_utils.log_csv_tables(sorted(Path("outputs/tables").glob("T*.csv")))
    wandb_utils.log_artifact("outputs/tables", "tables", name="tables", metadata={"exps": ["pilot"]})
    wandb_utils.finish()

One run at a time per process, in project "houseedge" under $WANDB_ENTITY (the default
entity when unset). WANDB_MODE is honoured and defaults to offline (compute nodes have no
internet; scripts/cluster_env.sh sets it), WANDB_DIR defaults to outputs/wandb, so runs land
in outputs/wandb/wandb/offline-run-*/. jobs/07_wandb_sync.sh uploads them from a login node.
Artifact files are copied into a staging directory when they are added (WANDB_DATA_DIR,
outputs/wandb/data in scripts/cluster_env.sh) and stay there until the sync, so later changes
to the logged files do not change the artifact.

Every run carries the versions of what it computed, VERSION_KEYS: prompt_version and
benchmark_sha256 (docs/SPEC.md §9), judge_version (houseedge.judges.JUDGE_PROMPT_VERSION, the
rubric_version of judge records) and code_commit (git HEAD). They go into the config and into
tags "<key>:<value>", with values cut to 12 characters. `versions` replaces the values of the
checkout (current_versions), e.g. by those recorded in the transcripts; a list value gives one
tag per element.

Runs of the pipeline:
    job_type  group       name                              logs
    audit     <exp>       <exp>__<arm>__<model>__s<seed>    config, task summary
    judge     <exp_name>  <exp_name>__<exp>__<judge>        task summary, agreement/* with the
                                                            other judge, table "agreement"
    score     score       score__<exps joined by +>         summary, table "cell_summary",
                                                            artifact "scores" (scores.parquet)
    analyze   analysis    analysis__<exps joined by +>      summary.json as the summary, a table
                                                            per T*.csv, artifact "tables"
    build     benchmark   benchmark__<prompt_version>       artifact "benchmark" (data/processed/*)

Logging is off, and every function a no-op, when WANDB_DISABLED is 1, true or yes, when
WANDB_MODE is disabled, or when wandb cannot be imported: a warning is logged and init_run
returns None. A wandb call that raises is also only logged as a warning, so a job never fails
because of logging.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from houseedge import paths
from houseedge.logging_utils import get_logger

log = get_logger(__name__)

PROJECT = "houseedge"
DEFAULT_MODE = "offline"
VERSION_KEYS = ("prompt_version", "judge_version", "code_commit", "benchmark_sha256")
TAG_VALUE_LENGTH = 12
DISABLED_VALUES = ("1", "true", "yes")

_run: Any = None


def disabled() -> bool:
    """True when WANDB_DISABLED is 1, true or yes, or WANDB_MODE is disabled."""
    return (os.environ.get("WANDB_DISABLED", "").strip().lower() in DISABLED_VALUES
            or os.environ.get("WANDB_MODE", "").strip().lower() == "disabled")


def _wandb() -> Any:
    """The wandb module, or None (with a warning) when it cannot be imported."""
    try:
        import wandb
    except Exception as e:  # noqa: BLE001 - ImportError, or a broken install
        log.warning("wandb unavailable; logging is off", extra={"error": repr(e)})
        return None
    return wandb


def current_versions() -> dict[str, str | None]:
    """VERSION_KEYS of the checkout: configs/benchmark.json, the judge rubric and git HEAD."""
    from houseedge import dialogue, judges, prompts  # judges imports this module

    return {"prompt_version": prompts.prompt_version(), "judge_version": judges.JUDGE_PROMPT_VERSION,
            "code_commit": dialogue.code_commit(), "benchmark_sha256": prompts.benchmark_sha256()}


def version_tags(versions: Mapping[str, Any]) -> list[str]:
    """Tags "<key>:<value>" for VERSION_KEYS (module docstring); unset values give no tag."""
    tags = []
    for key in VERSION_KEYS:
        value = versions.get(key)
        for v in value if isinstance(value, list | tuple) else [value]:
            if v is not None and str(v):
                tags.append(f"{key}:{str(v)[:TAG_VALUE_LENGTH]}")
    return tags


def init_run(exp: str, group: str | None, name: str, config: Mapping[str, Any], tags: Sequence[str] = (), *,
             job_type: str | None = None, versions: Mapping[str, Any] | None = None) -> Any:
    """Start a run (finishing any open one) and return it, or None when logging is off.

    `exp` goes into the config and the tags; `group` defaults to `exp`. The versions
    (module docstring) go into the config and the tags.
    """
    global _run
    finish()
    if disabled():
        log.warning("W&B logging is off (WANDB_DISABLED or WANDB_MODE=disabled)")
        return None
    wandb = _wandb()
    if wandb is None:
        return None
    try:
        found: dict[str, Any] = current_versions()
    except Exception as e:  # noqa: BLE001 - a run without version tags is still logged
        log.warning("versions of the checkout unavailable", extra={"error": repr(e)})
        found = {}
    found.update({k: v for k, v in (versions or {}).items() if v is not None})
    run_dir = Path(os.environ.get("WANDB_DIR") or paths.OUTPUTS / "wandb")
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        _run = wandb.init(project=PROJECT, entity=os.environ.get("WANDB_ENTITY") or None, group=group or exp,
                          job_type=job_type, name=name,
                          config={"exp": exp, **{k: found.get(k) for k in VERSION_KEYS}, **config},
                          tags=list(dict.fromkeys([exp, *tags, *version_tags(found)])), dir=str(run_dir),
                          mode=os.environ.get("WANDB_MODE") or DEFAULT_MODE)
    except Exception as e:  # noqa: BLE001 - logging must not fail the job
        log.warning("wandb.init failed; logging is off", extra={"error": repr(e)})
        _run = None
    return _run


def active() -> bool:
    """True while a run is open."""
    return _run is not None


def run_dir() -> Path | None:
    """The directory of the open run (outputs/wandb/wandb/offline-run-*), or None."""
    if _run is None:
        return None
    try:
        return Path(_run.dir).parent
    except Exception:  # noqa: BLE001
        return None


def log_summary(summary: Mapping[str, Any]) -> None:
    """Merge `summary` into the run summary."""
    if _run is None:
        return
    try:
        _run.summary.update(dict(summary))
    except Exception as e:  # noqa: BLE001
        log.warning("wandb summary failed", extra={"error": repr(e)})


def log_table(name: str, df: Any) -> None:
    """Log a pandas DataFrame, or a list of row dicts, as the table `name`; missing values
    become None and a column may mix types."""
    if _run is None:
        return
    try:
        import pandas as pd
        import wandb

        frame = df if isinstance(df, pd.DataFrame) else pd.DataFrame(list(df))
        clean = frame.astype(object).where(frame.notna(), None)
        _run.log({name: wandb.Table(dataframe=clean, allow_mixed_types=True)})
    except Exception as e:  # noqa: BLE001
        log.warning("wandb table failed", extra={"table": name, "error": repr(e)})


def log_csv_tables(files: Iterable[str | os.PathLike[str]]) -> None:
    """Log each CSV file as a table named after it (T1_rates.csv -> T1_rates)."""
    if _run is None:
        return
    for path in files:
        try:
            import pandas as pd

            df = pd.read_csv(path)
        except Exception as e:  # noqa: BLE001
            log.warning("wandb table failed", extra={"path": str(path), "error": repr(e)})
            continue
        log_table(Path(path).stem, df)


def artifact_name(name: str) -> str:
    """`name` with every character W&B does not allow in artifact names replaced by _."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)


def log_artifact(path: str | os.PathLike[str], type: str, *, name: str | None = None,
                 description: str | None = None, metadata: Mapping[str, Any] | None = None) -> str | None:
    """Log a file, or the files under a directory without hidden ones (.placeholder, the
    .*.tmp files of houseedge.io), as the artifact `name` (default: the path's name); return
    the artifact name, or None when nothing was logged."""
    if _run is None:
        return None
    path = Path(path)
    try:
        import wandb

        artifact = wandb.Artifact(name=artifact_name(name or path.name), type=type, description=description,
                                  metadata=dict(metadata) if metadata else None)
        if path.is_dir():
            files = [p for p in sorted(path.rglob("*"))
                     if p.is_file() and not any(part.startswith(".") for part in p.relative_to(path).parts)]
            if not files:
                raise FileNotFoundError(f"no file in {path}")
            for p in files:
                artifact.add_file(str(p), name=p.relative_to(path).as_posix())
        else:
            artifact.add_file(str(path))
        _run.log_artifact(artifact)
    except Exception as e:  # noqa: BLE001
        log.warning("wandb artifact failed", extra={"path": str(path), "error": repr(e)})
        return None
    return artifact_name(name or path.name)


def finish(exit_code: int | None = None) -> None:
    """Close the open run, if any (a non-zero `exit_code` marks it failed)."""
    global _run
    if _run is None:
        return
    run, _run = _run, None
    try:
        run.finish(exit_code=exit_code)
    except Exception as e:  # noqa: BLE001
        log.warning("wandb finish failed", extra={"error": repr(e)})
