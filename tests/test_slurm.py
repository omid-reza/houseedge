"""Tests for houseedge.slurm (array task groups of scripts/submit_slurm.sh) and dry runs of
submit_slurm.sh and retry_failed.sh on the committed grid configs (CLAUDE.md, template mechanics)."""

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
        result = subprocess.run(["bash", "scripts/submit_slurm.sh", "--dry-run", *args], cwd=paths.PROJECT_ROOT,
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr
        assert "Submitted batch job" not in result.stdout
        return [line for line in result.stdout.splitlines() if line.startswith("Command: ")]

    small, large, qwen27 = dry_run("-n", "audit_core")
    assert "--array=0-14,30-44%10" in small and f"--gres={MIG}" in small and "--time=0-00:30" in small
    assert "--array=15-24,45-54%10" in large and f"--gres={H100}" in large and "--mem=80G" in large
    assert "--array=25-29,55-59%10" in qwen27 and f"--gres={H100}" in qwen27 and "--time=0-00:45" in qwen27
    assert all("--account=def-yassine" in c and "--job-name=he_audit_core" in c for c in (small, large, qwen27))
    [only] = dry_run("-n", "audit_mitigation", "-m", "llama-3-1-8b,qwen3-8b")
    assert "--array=0-9%10" in only and "--time=0-01:00" in only and f"--gres={MIG}" in only
    # flags after -- go to every sbatch command, after the config's flags, quoted for eval
    [after] = dry_run("-n", "audit_mitigation", "-m", "llama-3-1-8b", "--", "--dependency=afterok:1:2", "--comment=a b")
    assert after.endswith(" --dependency=afterok:1:2 --comment=a\\ b scripts/run.sh")


@pytest.mark.skipif(shutil.which("jq") is None, reason="retry_failed.sh needs jq")
def test_retry_failed_dry_run_resubmits_the_failed_tasks_of_the_last_submission(tmp_path: Path) -> None:
    jobs_md = paths.OUTPUTS / "JOBS.md"
    before = jobs_md.read_bytes() if jobs_md.is_file() else None
    end = "2099-01-01T00:00:00"  # after every task summary, so no failed task counts as done since
    sacct = tmp_path / "sacct.txt"
    sacct.write_text("\n".join([
        f"100_1|he_pilot|FAILED|2026-10-20T20:00:00|{end}",  # an older submission
        f"200_0|he_pilot|FAILED|2026-10-23T10:10:51|{end}",
        f"200_1|he_pilot|COMPLETED|2026-10-23T10:10:51|{end}",
        f"201_3|he_pilot|TIMEOUT|2026-10-23T10:10:52|{end}",
        f"201_4|he_pilot|CANCELLED by 123|2026-10-23T10:10:52|{end}",
        "201_[5%2]|he_pilot|PENDING|2026-10-23T10:10:52|Unknown",
        f"300_2|he_judge|FAILED|2026-10-23T10:11:00|{end}",  # another job name
    ]) + "\n")
    result = subprocess.run(["bash", "scripts/retry_failed.sh", "pilot", "--sacct-file", str(sacct),
                             "--time-multiplier", "1.5", "--dry-run"], cwd=paths.PROJECT_ROOT,
                            capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "Submitted batch job" not in result.stdout
    # configs/pilot.json: indices 0-2 on a MIG slice, 3-5 on a full H100, 0-01:30, at most 2 at once
    mig, h100 = [line for line in result.stdout.splitlines() if line.startswith("Command: ")]
    assert mig.endswith(" --array=0%2 --time=0-02:15:00 scripts/run.sh") and f"--gres={MIG}" in mig
    assert h100.endswith(" --array=3-4%2 --time=0-02:15:00 scripts/run.sh") and f"--gres={H100}" in h100
    assert "submission 200, 201" in result.stderr and "100_1" not in result.stderr
    assert (jobs_md.read_bytes() if jobs_md.is_file() else None) == before
