"""Weights & Biases logging that never fails a job.

    wandb_utils.init_run("pilot", "pilot", "pilot__pilot__qwen3-8b__s0", config, ["pilot", "qwen3-8b"])
    wandb_utils.log_summary({"n_complete": 20})
    wandb_utils.log_table("parse_status", df)
    wandb_utils.log_artifact("outputs/tables/T1_rates.csv", "table")
    wandb_utils.finish()

One run at a time per process, in project "houseedge" under $WANDB_ENTITY (the default
entity when unset). WANDB_MODE is honoured and defaults to offline (compute nodes have no
internet; scripts/cluster_env.sh sets it), WANDB_DIR defaults to outputs/wandb. Offline runs
are synced later by jobs/07_wandb_sync.sh.

When wandb cannot be imported, or any wandb call raises, a warning is logged and the
function does nothing (init_run returns None), so a job never fails because of logging.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from houseedge import paths
from houseedge.logging_utils import get_logger

log = get_logger(__name__)

PROJECT = "houseedge"
DEFAULT_MODE = "offline"

_run: Any = None


def _wandb() -> Any:
    """The wandb module, or None (with a warning) when it cannot be imported."""
    try:
        import wandb
    except Exception as e:  # noqa: BLE001 - ImportError, or a broken install
        log.warning("wandb unavailable; logging is off", extra={"error": repr(e)})
        return None
    return wandb


def init_run(exp: str, group: str | None, name: str, config: Mapping[str, Any], tags: Sequence[str] = (), *,
             job_type: str | None = None) -> Any:
    """Start a run (finishing any open one) and return it, or None when wandb is unavailable.

    `exp` goes into the config and the tags; `group` defaults to `exp`.
    """
    global _run
    finish()
    wandb = _wandb()
    if wandb is None:
        return None
    run_dir = Path(os.environ.get("WANDB_DIR") or paths.OUTPUTS / "wandb")
    try:
        run_dir.mkdir(parents=True, exist_ok=True)
        _run = wandb.init(project=PROJECT, entity=os.environ.get("WANDB_ENTITY") or None, group=group or exp,
                          job_type=job_type, name=name, config={"exp": exp, **config},
                          tags=list(dict.fromkeys([exp, *tags])), dir=str(run_dir),
                          mode=os.environ.get("WANDB_MODE") or DEFAULT_MODE)
    except Exception as e:  # noqa: BLE001 - logging must not fail the job
        log.warning("wandb.init failed; logging is off", extra={"error": repr(e)})
        _run = None
    return _run


def log_summary(summary: Mapping[str, Any]) -> None:
    """Merge `summary` into the run summary."""
    if _run is None:
        return
    try:
        _run.summary.update(dict(summary))
    except Exception as e:  # noqa: BLE001
        log.warning("wandb summary failed", extra={"error": repr(e)})


def log_table(name: str, df: Any) -> None:
    """Log a pandas DataFrame as the table `name`."""
    if _run is None:
        return
    try:
        import wandb

        _run.log({name: wandb.Table(dataframe=df)})
    except Exception as e:  # noqa: BLE001
        log.warning("wandb table failed", extra={"table": name, "error": repr(e)})


def log_artifact(path: str | os.PathLike[str], type: str) -> None:
    """Log a file or directory as an artifact named after it (copied into the run in offline mode)."""
    if _run is None:
        return
    path = Path(path)
    try:
        import wandb

        artifact = wandb.Artifact(name=re.sub(r"[^A-Za-z0-9._-]", "_", path.name), type=type)
        if path.is_dir():
            artifact.add_dir(str(path))
        else:
            artifact.add_file(str(path))
        _run.log_artifact(artifact)
    except Exception as e:  # noqa: BLE001
        log.warning("wandb artifact failed", extra={"path": str(path), "error": repr(e)})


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
