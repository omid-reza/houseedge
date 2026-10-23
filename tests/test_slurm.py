"""Tests for houseedge.slurm (array task groups of scripts/submit_slurm.sh) and a dry run of
submit_slurm.sh on the committed audit configs (CLAUDE.md, template mechanics)."""

from __future__ import annotations

import importlib.util
import itertools
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from houseedge import io, paths, slurm
from houseedge.slurm import GridConfigError

MIG = "gpu:h100_3g.40gb:1"
H100 = "gpu:h100:1"


def grid(**slurm_block: Any) -> dict[str, Any]:
    return {"_comments": {"x": "y"}, "arm": ["core", "control"], "model": ["a", "b", "c"], "seed": [0, 1],
            "temperature": 0.7, "executor": {"exec_name": "audit"},
            "slurm": {"cores": 6, "time": "0-00:30", "memory": "64G", "gres": MIG, **slurm_block}}


def executor_combinations(config: dict[str, Any]) -> list[dict[str, Any]]:
    """The combinations src/executor.py runs, index by index."""
    spec = importlib.util.spec_from_file_location("executor", paths.PROJECT_ROOT / "src" / "executor.py")
    assert spec is not None and spec.loader is not None
    executor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(executor)
    variable = {k: v for k, v in config.items() if isinstance(v, list) and not executor.is_reserved(k)}
    return [dict(zip(variable, values)) for values in itertools.product(*variable.values())]


def test_combinations_follow_the_executor() -> None:
    config = grid()
    assert slurm.combinations(config) == executor_combinations(config)
    assert len(slurm.combinations(config)) == 12
    assert slurm.combinations(config)[:3] == [{"arm": "core", "model": "a", "seed": 0},
                                              {"arm": "core", "model": "a", "seed": 1},
                                              {"arm": "core", "model": "b", "seed": 0}]


@pytest.mark.parametrize(("indices", "spec"), [([0], "0"), ([0, 1, 2, 5, 7, 8], "0-2,5,7-8"),
                                               ([9, 3, 4, 3], "3-4,9"), ([], "")])
def test_array_spec(indices: list[int], spec: str) -> None:
    assert slurm.array_spec(indices) == spec


def test_one_group_without_by_model() -> None:
    [group] = slurm.task_groups(grid())
    assert group.indices == list(range(12)) and group.models == ["a", "b", "c"]
    assert group.line() == f"0-11|6|0-00:30|64G|{MIG}|a,b,c|12"


def test_by_model_splits_the_array() -> None:
    config = grid(by_model={"c": {"gres": H100, "memory": "80G", "time": "0-02:00"}})
    small, large = slurm.task_groups(config)
    assert (small.models, slurm.array_spec(small.indices)) == (["a", "b"], "0-3,6-9")
    assert (large.models, slurm.array_spec(large.indices)) == (["c"], "4-5,10-11")
    assert large.resources == {"cores": 6, "time": "0-02:00", "memory": "80G", "gres": H100}


def test_models_filter_and_shared_overrides() -> None:
    config = grid(by_model={"b": {"gres": H100}, "c": {"gres": H100}})
    [group] = slurm.task_groups(config, ["c", "b"])
    assert (group.models, slurm.array_spec(group.indices)) == (["b", "c"], "2-5,8-11")
    [group] = slurm.task_groups(config, ["a"])
    assert group.line() == f"0-1,6-7|6|0-00:30|64G|{MIG}|a|4"


def test_defaults_match_submit_slurm() -> None:
    config = {"seed": [0, 1], "executor": {}, "slurm": {"gres": None}}
    [group] = slurm.task_groups(config)
    assert group.line() == "0-1|1|0-02:59|5G|||2"


@pytest.mark.parametrize(("config", "models", "match"), [
    (grid(by_model={"z": {"gres": H100}}), None, "'z', which is not a model"),
    (grid(by_model={"a": {"partition": "x"}}), None, "keys from cores"),
    (grid(), ["a", "zz"], "--models: zz not in the grid"),
    (grid(memory="64G|x"), None, "contains"),
])
def test_invalid_configs(config: dict[str, Any], models: list[str] | None, match: str) -> None:
    with pytest.raises(GridConfigError, match=match):
        slurm.task_groups(config, models)


def test_cli(tmp_path: Path) -> None:
    path = tmp_path / "exp.json"
    io.save_json(path, grid(by_model={"c": {"gres": H100}}))
    result = CliRunner().invoke(slurm.main, [str(path), "--models", "a, c"])
    assert result.exit_code == 0, result.output
    assert result.output.splitlines() == [f"0-1,6-7|6|0-00:30|64G|{MIG}|a|4", f"4-5,10-11|6|0-00:30|64G|{H100}|c|4"]
    result = CliRunner().invoke(slurm.main, [str(path), "--models", "q"])
    assert result.exit_code != 0 and "--models: q" in result.output


@pytest.mark.skipif(shutil.which("jq") is None, reason="submit_slurm.sh needs jq")
def test_submit_dry_run_of_the_audit_configs() -> None:
    def dry_run(*args: str) -> list[str]:
        result = subprocess.run(["bash", "scripts/submit_slurm.sh", *args, "--dry-run"], cwd=paths.PROJECT_ROOT,
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr
        assert "Submitted batch job" not in result.stdout
        return [line for line in result.stdout.splitlines() if line.startswith("Command: ")]

    small, large = dry_run("-n", "audit_core")
    assert "--array=0-14,30-44%10" in small and f"--gres={MIG}" in small and "--time=0-00:30" in small
    assert "--array=15-29,45-59%10" in large and f"--gres={H100}" in large and "--mem=80G" in large
    assert all("--account=def-yassine" in c and "--job-name=he_audit_core" in c for c in (small, large))
    [only] = dry_run("-n", "audit_mitigation", "-m", "llama-3-1-8b,qwen3-8b")
    assert "--array=0-9%10" in only and "--time=0-01:00" in only and f"--gres={MIG}" in only
