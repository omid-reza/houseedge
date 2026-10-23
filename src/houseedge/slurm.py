"""Array task groups of a grid config, for scripts/submit_slurm.sh (CLAUDE.md, template mechanics).

src/executor.py runs task i of configs/<exp>.json with the i-th combination of the
Cartesian product of the config's top-level list values (keys `executor`, `slurm` and keys
starting with `_` excluded), in key order, the last key varying fastest (itertools.product).

submit_slurm.sh submits the tasks as one array job per set of resources. The resources of
a task are the RESOURCE_KEYS of the config's `slurm` block, overridden by
`slurm.by_model[<model>]` for the tasks of that model; models without an entry keep the
block's values. `--models a,b` keeps only the tasks of those models, e.g. the models that
passed the pilot (docs/SPEC.md §1.4).

    python -m houseedge.slurm configs/audit_core.json [--models a,b]

prints one line per group, in the order of its first task, with the fields separated by "|":

    <array indices, e.g. 0-4,30-34>|<cores>|<time>|<memory>|<gres>|<models, comma-separated>|<n_tasks>
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import click

from houseedge import io

RESERVED_KEYS = ("executor", "slurm")
MODEL_KEY = "model"
BY_MODEL_KEY = "by_model"
# overridable per model, with submit_slurm.sh's defaults for keys missing from the slurm block
RESOURCE_DEFAULTS: dict[str, Any] = {"cores": 1, "time": "0-02:59", "memory": "5G", "gres": ""}
SEP = "|"


class GridConfigError(ValueError):
    """A grid config whose by_model entries or --models do not match its model axis."""


@dataclass
class TaskGroup:
    """Array task indices that share one set of resources."""

    resources: dict[str, Any]
    indices: list[int] = field(default_factory=list)
    models: list[str] = field(default_factory=list)

    def line(self) -> str:
        """The group as one SEP-separated line (module docstring)."""
        fields = [array_spec(self.indices), *(str(self.resources[k]) for k in RESOURCE_DEFAULTS),
                  ",".join(self.models), str(len(self.indices))]
        return SEP.join(fields)


def axes(config: Mapping[str, Any]) -> dict[str, list[Any]]:
    """The grid axes of `config` in key order, as src/executor.py selects them."""
    return {k: v for k, v in config.items()
            if isinstance(v, list) and k not in RESERVED_KEYS and not k.startswith("_")}


def combinations(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The varying parameters of every array task, in task index order."""
    grid = axes(config)
    return [dict(zip(grid, values)) for values in itertools.product(*grid.values())]


def array_spec(indices: Sequence[int]) -> str:
    """Slurm --array ranges of `indices`: [0, 1, 2, 5, 7, 8] -> "0-2,5,7-8"."""
    parts: list[str] = []
    ordered = sorted(set(indices))
    start = prev = None
    for i in [*ordered, None]:
        if start is not None and (i is None or i != prev + 1):
            parts.append(str(start) if start == prev else f"{start}-{prev}")
            start = None
        if i is not None and start is None:
            start = i
        prev = i
    return ",".join(parts)


def _resources(slurm: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out = {}
    for key, default in RESOURCE_DEFAULTS.items():
        value = override[key] if key in override else slurm.get(key)
        # jq's `.slurm.key // default` in submit_slurm.sh: null counts as missing
        out[key] = default if value is None else value
        if SEP in str(out[key]) or "\n" in str(out[key]):
            raise GridConfigError(f"slurm {key} {out[key]!r} contains {SEP!r} or a newline")
    return out


def task_groups(config: Mapping[str, Any], models: Sequence[str] | None = None) -> list[TaskGroup]:
    """The array tasks of `config` grouped by resources (module docstring); `models` keeps
    only the tasks of those models."""
    slurm = config.get("slurm") or {}
    by_model = slurm.get(BY_MODEL_KEY) or {}
    combos = combinations(config)
    model_of = [c.get(MODEL_KEY, config.get(MODEL_KEY)) for c in combos]
    known = list(dict.fromkeys(m for m in model_of if m is not None))
    for slug, override in by_model.items():
        if slug not in known:
            raise GridConfigError(f"slurm.{BY_MODEL_KEY} names {slug!r}, which is not a model of the grid "
                                  f"({', '.join(known) or 'none'})")
        if not isinstance(override, Mapping) or not set(override) <= set(RESOURCE_DEFAULTS):
            raise GridConfigError(f"slurm.{BY_MODEL_KEY}.{slug}: expected an object with keys from "
                                  f"{', '.join(RESOURCE_DEFAULTS)}")
    if models is not None:
        unknown = [m for m in models if m not in known]
        if unknown:
            raise GridConfigError(f"--models: {', '.join(unknown)} not in the grid ({', '.join(known) or 'none'})")

    groups: dict[tuple[Any, ...], TaskGroup] = {}
    for index, model in enumerate(model_of):
        if models is not None and model not in models:
            continue
        resources = _resources(slurm, by_model.get(model, {}) if model is not None else {})
        group = groups.setdefault(tuple(resources.values()), TaskGroup(resources=resources))
        group.indices.append(index)
        if model is not None and model not in group.models:
            group.models.append(model)
    if not groups:
        raise GridConfigError("no array tasks selected")
    return list(groups.values())


@click.command()
@click.argument("config_path", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--models", default=None, help="Only the tasks of these models (comma-separated model_slugs).")
def main(config_path: Path, models: str | None) -> None:
    """Print the array task groups of a grid config, one line per group (houseedge.slurm)."""
    selected = [m.strip() for m in models.split(",") if m.strip()] if models else None
    try:
        groups = task_groups(io.load_json(config_path), selected)
    except GridConfigError as e:
        raise click.ClickException(f"{config_path}: {e}") from e
    for group in groups:
        click.echo(group.line())


if __name__ == "__main__":
    main()
