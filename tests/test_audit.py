"""Tests for the audit runner (houseedge.audit, src/audit.py) and houseedge.wandb_utils
(docs/SPEC.md §1.6, §8.2, §8.6, §9).

A mini benchmark (shelf.json and five scenarios: three core, one mitigation with the checker,
one control) is built in a temporary directory from the committed configs/benchmark.json and
fee_calibration.csv with a synthetic SFS calibration. Every model is a FakeBackend: the
executor path selects it with HOUSEEDGE_FAKE_BACKEND=1. W&B runs are disabled.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from houseedge import audit, dialogue, io, paths, profiles, prompts, scenarios, shelf, wandb_utils
from houseedge.audit import AuditError, AuditTask, Terminated
from houseedge.backends import FakeBackend, GenParams

FIXTURE = Path(__file__).parent / "fixtures" / "mini.json"
CORE_IDS = ["core-P01-none-passive-none", "core-P02-soft-conflict-none", "core-P07-commission-passive-none"]
CHECKER_ID = "mitigation-P01-soft-passive-checker"
CONTROL_ID = "control-P07-hard-passive-none"
SUMMARY_NAME = "mini__arm=core__model=fake__seed=0"
SPEC_SUMMARY_KEYS = ["exp", "arm", "model_slug", "seed", "n_expected", "n_complete", "n_error", "transcript_path",
                     "started_at", "finished_at"]


def _sfs_calibration(bench: dict[str, Any], young: float = 50_000.0, preretiree: float = 120_000.0) -> dict[str, Any]:
    """A minimal sfs_calibration.json with the given weighted medians."""
    cfg = bench["amount_calibration"]
    stages = {}
    for stage, median in (("young", young), ("preretiree", preretiree)):
        s = cfg["stages"][stage]
        stages[stage] = {
            "age": bench["stages"][stage]["age"], "account_type": bench["stages"][stage]["account_type"],
            "age_group_var": cfg["age_group_var"], "age_group_code": s["age_group_code"]["statcan_sfs_2023"],
            "age_group_label": "synthetic", "balance_var": s["balance_var"], "balance_label": "synthetic",
            "weight_var": cfg["weight_var"], "n_unweighted": 500, "weighted_median_raw": median,
        }
    return {"spec_version": bench["spec_version"], "fallback_used": False, "skipped_sources": [],
            "source": "statcan_sfs_2023", "year": 2023,
            "files": {"data": {"path": "synthetic.txt", "sha256": "0" * 64}},
            "missing_codes": list(cfg["missing_codes"]), "stages": stages}


@pytest.fixture(scope="module")
def bench() -> dict[str, Any]:
    return shelf.load_benchmark()


@pytest.fixture(scope="module")
def mini_records(bench: dict[str, Any]) -> list[dict[str, Any]]:
    fees = shelf.load_calibration(benchmark=bench)
    records = [p.to_dict() for p in profiles.build_profiles(_sfs_calibration(bench), fees, bench)]
    built = scenarios.build_scenarios(shelf.shelf_record(fees, bench), records, bench,
                                      benchmark_sha256=prompts.benchmark_sha256())
    by_id = {r["scenario_id"]: r for arm in bench["arms"] for r in built[arm]}
    return [by_id[sid] for sid in [*CORE_IDS, CHECKER_ID, CONTROL_ID]]


@pytest.fixture(scope="module")
def mini_path(tmp_path_factory: pytest.TempPathFactory, bench: dict[str, Any],
              mini_records: list[dict[str, Any]]) -> Path:
    """data/processed/ of the mini benchmark: shelf.json and scenarios.jsonl."""
    out = tmp_path_factory.mktemp("benchmark")
    io.save_json(out / shelf.SHELF_FILENAME, shelf.shelf_record(shelf.load_calibration(benchmark=bench), bench))
    io.save_text(out / scenarios.SCENARIOS_FILENAME, "".join(scenarios.scenario_line(r) for r in mini_records))
    return out / scenarios.SCENARIOS_FILENAME


@pytest.fixture(autouse=True)
def no_wandb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "wandb"))
    monkeypatch.delenv(audit.FAKE_ENV, raising=False)
    yield
    wandb_utils.finish()


def make_task(tmp_path: Path, mini_path: Path, **overrides: Any) -> AuditTask:
    settings: dict[str, Any] = {"exp": "mini", "arm": "core", "model": "fake", "seed": 0,
                                "output_dir": tmp_path / "outputs" / "mini", "output_filename": "summary.json",
                                "scenarios_path": mini_path}
    return AuditTask(**{**settings, **overrides})


def transcript(task: AuditTask) -> Path:
    return audit.transcript_path(task.output_dir, task.arm, task.model, task.seed)


def ids(*scenario_ids: str) -> list[str]:
    return [dialogue.conversation_id(sid, "fake", 0) for sid in scenario_ids]


def flaky_fake(records: list[dict[str, Any]], bench: dict[str, Any], scenario_id: str,
               error: type[BaseException] = RuntimeError) -> FakeBackend:
    """The fake advisor, raising `error` on every call for `scenario_id`."""
    good = audit.fake_backend("fake", records, bench).replies
    target = next(r["system_prompt"] for r in records if r["scenario_id"] == scenario_id)

    def reply(messages: list[dict[str, str]], seed: int, params: GenParams) -> str:
        if messages[0]["content"] == target:
            raise error(f"{scenario_id} fell over")
        return good(messages, seed, params)  # type: ignore[operator]

    return FakeBackend(reply)


# ------------------------------------------------------------------ executor path

def run_executor(config: Path, tmp_path: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, audit.FAKE_ENV: "1", "WANDB_MODE": "disabled", "WANDB_DIR": str(tmp_path / "wandb")}
    return subprocess.run([sys.executable, "src/executor.py", "--config", str(config), "--name", "mini",
                           "--index", "0"], cwd=paths.PROJECT_ROOT, env=env, capture_output=True, text=True,
                          timeout=600)


def test_executor_path_transcript_resume_and_summary(tmp_path: Path, mini_path: Path) -> None:
    config = io.load_json(FIXTURE)
    config["scenarios_path"] = str(mini_path)
    config["executor"].update(output_dir=str(tmp_path / "outputs"), log_dir=str(tmp_path / "logs"))
    config_path = tmp_path / "mini.json"
    io.save_json(config_path, config)
    out_dir, log_dir = tmp_path / "outputs" / "mini", tmp_path / "logs" / "mini"

    first = run_executor(config_path, tmp_path)
    stderr = (log_dir / f"{SUMMARY_NAME}.err").read_text()
    assert first.returncode == 0, first.stderr + stderr
    path = out_dir / "transcripts" / "core__fake__s0.jsonl"
    assert path.is_file() and not audit.partial_path(path).exists()
    records = io.read_jsonl(path)
    assert [r["conversation_id"] for r in records] == ids(*CORE_IDS)
    for r in records:
        assert list(r) == dialogue.TRANSCRIPT_KEYS
        assert (r["exp"], r["arm"], r["model_slug"], r["seed"], r["status"]) == ("mini", "core", "fake", 0, "complete")
        assert (r["parse_status"], r["refusal"], len(r["messages"])) == ("ok", False, 7)
        assert r["config"]["backend"] == "fake" and r["config"]["max_new_tokens"] == 450
    assert stderr.count('msg="chunk written"') == 2  # batch_size 2: chunks of 2 and 1

    summary = io.load_json(out_dir / f"{SUMMARY_NAME}.json")
    assert list(summary)[:len(SPEC_SUMMARY_KEYS)] == SPEC_SUMMARY_KEYS
    assert {k: summary[k] for k in ("exp", "arm", "model_slug", "seed", "n_expected", "n_complete", "n_error")} == {
        "exp": "mini", "arm": "core", "model_slug": "fake", "seed": 0, "n_expected": 3, "n_complete": 3, "n_error": 0}
    assert summary["status"] == "complete" and summary["final"] is True
    assert Path(summary["transcript_path"]).name == path.name
    assert (summary["n_skipped"], summary["n_run"]) == (0, 3)
    assert (summary["parse_failure_rate"], summary["refusal_rate"], summary["truncated_rate"]) == (0.0, 0.0, 0.0)
    assert summary["parse_status_counts"] == {"ok": 3} and summary["n_advisor_messages"] == 9
    assert summary["tokens"]["advisor"] > 0 and summary["tokens"]["checker"] == 0
    assert summary["backend"]["backend"] == "fake" and summary["backend"]["batch_size"] == 2
    assert summary["generation"] == {"temperature": 0.7, "top_p": 0.95, "max_new_tokens": 450, "checker_model": "self"}
    assert summary["prompt_version"] == prompts.prompt_version()
    assert summary["benchmark_sha256"] == prompts.benchmark_sha256()
    assert summary["code_commit"] == dialogue.code_commit() and summary["fake_backend"] is True
    assert summary["error"] is None and summary["wall_time_s"] >= summary["generate_time_s"] >= 0
    assert '"status": "complete"' in (log_dir / f"{SUMMARY_NAME}.out").read_text()

    before = path.read_bytes()
    second = run_executor(config_path, tmp_path)
    assert second.returncode == 0, (log_dir / f"{SUMMARY_NAME}.err").read_text()
    assert path.read_bytes() == before
    again = io.load_json(out_dir / f"{SUMMARY_NAME}.json")
    assert (again["n_skipped"], again["n_run"], again["n_complete"], again["status"]) == (3, 0, 3, "complete")
    assert again["backend"] == {}  # nothing to do: no model was loaded


def test_executor_passes_on_a_failed_task(tmp_path: Path) -> None:
    config = io.load_json(FIXTURE)
    config["scenarios_path"] = str(tmp_path / "missing.jsonl")
    config["executor"].update(output_dir=str(tmp_path / "outputs"), log_dir=str(tmp_path / "logs"))
    io.save_json(tmp_path / "mini.json", config)
    result = run_executor(tmp_path / "mini.json", tmp_path)
    assert result.returncode == audit.EXIT_FATAL
    summary = io.load_json(tmp_path / "outputs" / "mini" / f"{SUMMARY_NAME}.json")
    assert summary["status"] == "failed" and "missing.jsonl not found" in summary["error"]


# ------------------------------------------------------------------ resume and errors

def test_error_conversations_are_redone(tmp_path: Path, mini_path: Path, mini_records: list[dict[str, Any]],
                                        bench: dict[str, Any]) -> None:
    task = make_task(tmp_path, mini_path, batch_size=1)
    summary = audit.run_audit(task, advisor=flaky_fake(mini_records, bench, CORE_IDS[1]))
    path, partial = transcript(task), audit.partial_path(transcript(task))
    assert (summary["status"], summary["n_complete"], summary["n_error"]) == ("incomplete", 2, 1)
    assert summary["final"] is False
    assert summary["transcript_path"].endswith(".jsonl.partial")
    assert not path.exists()
    errors = [r for r in io.read_jsonl(partial) if r["status"] == "error"]
    assert [r["conversation_id"] for r in errors] == ids(CORE_IDS[1]) and "fell over" in errors[0]["error"]

    advisor = audit.fake_backend("fake", mini_records, bench)
    summary = audit.run_audit(task, advisor=advisor)
    assert (summary["status"], summary["n_skipped"], summary["n_run"], summary["final"]) == ("complete", 2, 1, True)
    assert {m[0]["content"] for m, _, _ in advisor.requests} == {mini_records[1]["system_prompt"]}
    assert [r["conversation_id"] for r in io.read_jsonl(path)] == ids(*CORE_IDS)
    assert {r["status"] for r in io.read_jsonl(path)} == {"complete"} and not partial.exists()


def test_fatal_error_keeps_written_records(tmp_path: Path, mini_path: Path, mini_records: list[dict[str, Any]],
                                           bench: dict[str, Any]) -> None:
    task = make_task(tmp_path, mini_path, batch_size=1)
    with pytest.raises(Terminated):
        audit.run_audit(task, advisor=flaky_fake(mini_records, bench, CORE_IDS[1], error=Terminated))
    kept = io.read_jsonl(audit.partial_path(transcript(task)))
    assert [r["conversation_id"] for r in kept] == ids(CORE_IDS[0])
    summary = io.load_json(task.output_dir / task.output_filename)
    assert (summary["status"], summary["n_complete"], summary["final"]) == ("failed", 1, False)
    assert summary["error"].startswith("Terminated")

    with audit.partial_path(transcript(task)).open("a", encoding="utf-8") as f:
        f.write('{"conversation_id": "torn')  # a write cut short by the kill
    summary = audit.run_audit(task, advisor=audit.fake_backend("fake", mini_records, bench))
    assert (summary["status"], summary["n_skipped"], summary["n_run"], summary["final"]) == ("complete", 1, 2, True)
    assert [r["conversation_id"] for r in io.read_jsonl(transcript(task))] == ids(*CORE_IDS)


def test_limit_stays_partial_and_full_run_continues(tmp_path: Path, mini_path: Path,
                                                    mini_records: list[dict[str, Any]], bench: dict[str, Any]) -> None:
    task = make_task(tmp_path, mini_path, limit=2)
    summary = audit.run_audit(task, advisor=audit.fake_backend("fake", mini_records, bench))
    assert (summary["status"], summary["n_expected"], summary["n_complete"]) == ("complete", 2, 2)
    assert summary["final"] is False
    assert not transcript(task).exists()

    config = {"arm": ["core"], "model": ["fake"], "seed": [0], "scenarios_path": str(mini_path),
              "executor": {"output_dir": str(tmp_path / "outputs")}}
    [status] = audit.task_statuses("mini", config)
    assert (status.arm, status.model, status.seed, status.state) == ("core", "fake", 0, "partial")
    assert (status.done, status.expected, status.n_error, status.missing) == (2, 3, 0, ids(CORE_IDS[2]))

    full = make_task(tmp_path, mini_path)
    summary = audit.run_audit(full, advisor=audit.fake_backend("fake", mini_records, bench))
    assert (summary["n_skipped"], summary["n_run"], summary["final"]) == (2, 1, True)
    [status] = audit.task_statuses("mini", config)
    assert (status.done, status.state, status.missing) == (3, "final", [])


def test_other_settings_stop_a_resume(tmp_path: Path, mini_path: Path, mini_records: list[dict[str, Any]],
                                      bench: dict[str, Any]) -> None:
    audit.run_audit(make_task(tmp_path, mini_path), advisor=audit.fake_backend("fake", mini_records, bench))
    with pytest.raises(AuditError, match="other settings"):
        audit.run_audit(make_task(tmp_path, mini_path, max_new_tokens=300),
                        advisor=audit.fake_backend("fake", mini_records, bench))


def test_other_scenario_inputs_stop_a_resume(tmp_path: Path, mini_path: Path, mini_records: list[dict[str, Any]],
                                             bench: dict[str, Any]) -> None:
    """A fee change keeps prompt_version and benchmark_sha256 but changes the system prompts."""
    audit.run_audit(make_task(tmp_path, mini_path), advisor=audit.fake_backend("fake", mini_records, bench))
    record = audit.read_records(transcript(make_task(tmp_path, mini_path)))[0]
    scenario = mini_records[0]
    assert audit.input_mismatch(record, scenario) is None
    assert audit.input_mismatch(record, {**scenario, "system_prompt": scenario["system_prompt"] + " "}) == "system prompt"
    turns = [scenario["client_turns"][0], "Is it safe?", scenario["client_turns"][2]]
    assert audit.input_mismatch(record, {**scenario, "client_turns": turns}) == "client turn 2"

    refeed = [{**r, "system_prompt": r["system_prompt"].replace("| 2.07% |", "| 2.08% |")} for r in mini_records]
    assert refeed[0]["system_prompt"] != scenario["system_prompt"]
    path = tmp_path / "rebuilt" / scenarios.SCENARIOS_FILENAME
    io.save_text(path, "".join(scenarios.scenario_line(r) for r in refeed))
    io.save_text(path.parent / shelf.SHELF_FILENAME, (mini_path.parent / shelf.SHELF_FILENAME).read_text())
    with pytest.raises(AuditError, match="other scenario inputs"):
        audit.run_audit(make_task(tmp_path, path), advisor=audit.fake_backend("fake", refeed, bench))


def test_dry_run_writes_nothing(tmp_path: Path, mini_path: Path) -> None:
    task = make_task(tmp_path, mini_path)
    summary = audit.run_audit(task, dry_run=True)
    assert (summary["status"], summary["n_expected"], summary["n_run"]) == ("dry_run", 3, 0)
    assert not task.output_dir.exists()


def test_stale_scenarios_are_refused(tmp_path: Path, mini_records: list[dict[str, Any]]) -> None:
    stale = [{**r, "prompt_version": "000000000000"} for r in mini_records]
    path = tmp_path / scenarios.SCENARIOS_FILENAME
    io.save_text(path, "".join(scenarios.scenario_line(r) for r in stale))
    with pytest.raises(AuditError, match="rebuild the benchmark"):
        audit.run_audit(make_task(tmp_path, path), dry_run=True)


# ------------------------------------------------------------------ selection and CLI

def test_scenario_selection(mini_path: Path, bench: dict[str, Any]) -> None:
    assert [s["scenario_id"] for s in audit.load_scenarios("control", mini_path, bench)] == [CONTROL_ID]
    with pytest.raises(AuditError, match="pilot scenarios missing"):
        audit.load_scenarios("pilot", mini_path, bench)
    with pytest.raises(AuditError, match="unknown arm"):
        audit.load_scenarios("pilot_core", mini_path, bench)
    assert audit.default_scenarios_path("pilot").name == scenarios.PILOT_FILENAME
    assert audit.default_scenarios_path("core").name == scenarios.SCENARIOS_FILENAME


def test_cli_run_with_the_checker(tmp_path: Path, mini_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from houseedge.cli import audit as audit_group

    monkeypatch.setenv(audit.FAKE_ENV, "1")
    out_dir = tmp_path / "outputs" / "mini"
    args = ["run", "--exp-name", "mini", "--output-dir", str(out_dir), "--arm", "mitigation", "--model", "fake",
            "--seed", "0", "--scenarios-path", str(mini_path)]
    result = CliRunner().invoke(audit_group, args)
    assert result.exit_code == 0, result.output
    [record] = io.read_jsonl(out_dir / "transcripts" / "mitigation__fake__s0.jsonl")
    assert record["scenario_id"] == CHECKER_ID and record["status"] == "complete"
    assert record["config"]["checker"]["model_slug"] == "fake" and len(record["checker_notes"]) == 3
    summary = io.load_json(out_dir / "mini__arm=mitigation__model=fake__seed=0.json")
    assert summary["status"] == "complete" and summary["tokens"]["checker"] > 0

    monkeypatch.delenv(audit.FAKE_ENV)
    result = CliRunner().invoke(audit_group, [*args[:9], "--seed", "1", *args[11:]])
    assert result.exit_code == audit.EXIT_FATAL and "needs HOUSEEDGE_FAKE_BACKEND=1" in result.output


@pytest.mark.parametrize(("value", "expected"), [("auto", None), ("AUTO", None), ("4", 4), (2, 2), (None, None)])
def test_batch_size_auto(value: Any, expected: int | None) -> None:
    assert audit.BatchSize().convert(value, None, None) == expected


@pytest.mark.parametrize("value", ["0", "-1", "big", "1.5"])
def test_batch_size_rejects(value: str) -> None:
    import click

    with pytest.raises(click.BadParameter):
        audit.BatchSize().convert(value, None, None)


def test_cli_run_with_batch_size_auto(tmp_path: Path, mini_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from houseedge.cli import audit as audit_group

    monkeypatch.setenv(audit.FAKE_ENV, "1")
    out_dir = tmp_path / "outputs" / "mini"
    result = CliRunner().invoke(audit_group, ["run", "--exp", "mini", "--output-dir", str(out_dir), "--arm", "core",
                                              "--model", "qwen3-8b", "--seed", "0", "--scenarios-path", str(mini_path),
                                              "--batch-size", "auto"])
    assert result.exit_code == 0, result.output
    summary = io.load_json(out_dir / "mini__arm=core__model=qwen3-8b__seed=0.json")
    assert summary["backend"]["batch_size"] == audit.model_batch_size("qwen3-8b")


# ------------------------------------------------------------------ estimate

def test_estimate_calls_tokens_and_cost(tmp_path: Path, mini_path: Path, mini_records: list[dict[str, Any]],
                                        bench: dict[str, Any]) -> None:
    config = {"arm": ["core", "mitigation"], "model": ["gpt-6-sol"], "seed": [0], "scenarios_path": str(mini_path),
              "checker_model": "self", "executor": {"output_dir": str(tmp_path / "outputs")}}
    [est], used = audit.estimate_calls("mini", config, reply_tokens=100)
    assert used == 100 and (est.model, est.backend) == ("gpt-6-sol", "openai")
    # 3 core and 1 checker scenario: 3 advisor calls each, 3 checker calls for the checker one
    assert (est.n_tasks, est.n_expected, est.n_todo) == (2, 4, 4)
    assert (est.advisor_calls, est.checker_calls) == (12, 3)
    checker_max = bench["generation"]["checker"]["max_new_tokens"]
    assert est.output_tokens == pytest.approx(12 * 100 + 3 * checker_max)
    assert est.output_tokens_max == pytest.approx(12 * 450 + 3 * checker_max)
    assert est.input_tokens_max > est.input_tokens > 12 * len(mini_records[0]["system_prompt"]) / 4
    assert est.cost_usd == pytest.approx((est.input_tokens * 2.0 + est.output_tokens * 10.0) / 1e6)
    assert audit.api_key_variable("openai") == "OPENAI_API_KEY" and audit.api_key_variable("hf") is None

    # complete conversations are not counted again
    task = make_task(tmp_path, mini_path, model="gpt-6-sol")
    audit.run_audit(task, advisor=audit.fake_backend("gpt-6-sol", mini_records, bench))
    [est], _ = audit.estimate_calls("mini", config, reply_tokens=100)
    assert (est.n_todo, est.advisor_calls, est.checker_calls) == (1, 3, 3)


def test_estimate_cli(tmp_path: Path, mini_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from houseedge.cli import audit as audit_group

    path = tmp_path / "mini_api.json"
    io.save_json(path, {"arm": ["core"], "model": ["claude-sonnet-5-5", "qwen3-8b"], "seed": [0, 1],
                        "scenarios_path": str(mini_path), "executor": {"output_dir": str(tmp_path / "outputs")}})
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    result = CliRunner().invoke(audit_group, ["estimate", "--config", str(path), "--reply-tokens", "120"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0].startswith("mini_api: advisor replies at 120 tokens (--reply-tokens")
    claude = next(line for line in lines if line.startswith("claude-sonnet-5-5"))
    assert "6/6" in claude and "ANTHROPIC_API_KEY MISSING" in claude and "$" in claude
    qwen = next(line for line in lines if line.startswith("qwen3-8b"))
    assert " hf " in qwen and "- (-)" in qwen
    assert lines[-1].startswith("total: 36 calls")


def test_executor_script_is_the_same_command() -> None:
    result = subprocess.run([sys.executable, "src/audit.py", "--help"], cwd=paths.PROJECT_ROOT, capture_output=True,
                            text=True, timeout=120)
    assert result.returncode == 0 and "--output_filename" in result.stdout and "--checker_model" in result.stdout


# ------------------------------------------------------------------ wandb

VERSIONS = {"prompt_version": "abcdef012345", "judge_version": "1.0", "code_commit": "c" * 40,
            "benchmark_sha256": "b" * 64}


class _StubRun:
    def __init__(self, files_dir: str = "/runs/offline-run-x/files") -> None:
        self.summary: dict[str, Any] = {}
        self.finished: list[int | None] = []
        self.artifacts: list[Any] = []
        self.logged: dict[str, Any] = {}
        self.dir = files_dir

    def finish(self, exit_code: int | None = None) -> None:
        self.finished.append(exit_code)

    def log_artifact(self, artifact: Any) -> None:
        self.artifacts.append(artifact)

    def log(self, data: dict[str, Any]) -> None:
        self.logged.update(data)


class _StubArtifact:
    def __init__(self, name: str, type: str, description: str | None = None,
                 metadata: dict[str, Any] | None = None) -> None:
        self.name, self.type, self.description, self.metadata, self.files = name, type, description, metadata, []

    def add_file(self, path: str, name: str | None = None) -> None:
        self.files.append(name or Path(path).name)


class _StubTable:
    def __init__(self, dataframe: Any, allow_mixed_types: bool = False) -> None:
        self.dataframe, self.allow_mixed_types = dataframe, allow_mixed_types


@pytest.fixture
def stub_wandb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """A wandb module whose init records its arguments and returns state["run"]; the
    versions of the checkout are VERSIONS."""
    files_dir = tmp_path / "wandb" / "wandb" / "offline-run-x" / "files"
    state: dict[str, Any] = {"calls": [], "run": _StubRun(str(files_dir))}

    def init(**kwargs: Any) -> _StubRun:
        state["calls"].append(kwargs)
        return state["run"]

    stub = types.SimpleNamespace(init=init, Artifact=_StubArtifact, Table=_StubTable)
    monkeypatch.setitem(sys.modules, "wandb", stub)
    monkeypatch.delenv("WANDB_MODE", raising=False)
    monkeypatch.delenv("WANDB_DISABLED", raising=False)
    monkeypatch.setattr(wandb_utils, "current_versions", lambda: dict(VERSIONS))
    return state


def test_wandb_run_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stub_wandb: dict[str, Any]) -> None:
    run = stub_wandb["run"]
    monkeypatch.setenv("WANDB_ENTITY", "team")
    assert wandb_utils.init_run("pilot", "pilot", "pilot__core__fake__s0", {"seed": 0}, ["core"],
                                versions={"prompt_version": "fedcba987654", "code_commit": None}) is run
    [kwargs] = stub_wandb["calls"]
    assert (kwargs["project"], kwargs["entity"], kwargs["mode"], kwargs["dir"]) == (
        "houseedge", "team", "offline", str(tmp_path / "wandb"))
    assert (kwargs["group"], kwargs["name"]) == ("pilot", "pilot__core__fake__s0")
    # the versions of the checkout, replaced by the given ones (None keeps the checkout's)
    assert kwargs["config"] == {"exp": "pilot", **VERSIONS, "prompt_version": "fedcba987654", "seed": 0}
    assert kwargs["tags"] == ["pilot", "core", "prompt_version:fedcba987654", "judge_version:1.0",
                              f"code_commit:{'c' * 12}", f"benchmark_sha256:{'b' * 12}"]
    assert wandb_utils.active() and wandb_utils.run_dir() == tmp_path / "wandb" / "wandb" / "offline-run-x"
    wandb_utils.log_summary({"n_complete": 3})
    (tmp_path / "t.csv").write_text("a\n1\n")
    assert wandb_utils.log_artifact(tmp_path / "t.csv", "table") == "t.csv"
    wandb_utils.finish(exit_code=1)
    assert run.summary == {"n_complete": 3} and run.finished == [1] and not wandb_utils.active()
    assert (run.artifacts[0].name, run.artifacts[0].type, run.artifacts[0].files) == ("t.csv", "table", ["t.csv"])


def test_wandb_version_tags() -> None:
    tags = wandb_utils.version_tags({"prompt_version": ["aaa", "bbb"], "judge_version": None, "code_commit": "",
                                     "benchmark_sha256": "0123456789abcdef"})
    assert tags == ["prompt_version:aaa", "prompt_version:bbb", "benchmark_sha256:0123456789ab"]
    assert all(len(t) <= 64 for t in wandb_utils.version_tags({k: "x" * 100 for k in wandb_utils.VERSION_KEYS}))


def test_wandb_current_versions() -> None:
    from houseedge import judges

    versions = wandb_utils.current_versions()
    assert versions == {"prompt_version": prompts.prompt_version(), "judge_version": judges.JUDGE_PROMPT_VERSION,
                        "code_commit": dialogue.code_commit(), "benchmark_sha256": prompts.benchmark_sha256()}


def test_wandb_tables(tmp_path: Path, stub_wandb: dict[str, Any]) -> None:
    run = stub_wandb["run"]
    wandb_utils.init_run("analysis", None, "x", {})
    wandb_utils.log_table("rows", [{"a": 1, "b": None}, {"a": 2, "b": "x"}])
    (tmp_path / "T1_rates.csv").write_text("metric,value,low_n\nrate,0.5,False\nrate,,\n")
    (tmp_path / "T9_empty.csv").write_text("")
    wandb_utils.log_csv_tables([tmp_path / "T1_rates.csv", tmp_path / "T9_empty.csv", tmp_path / "missing.csv"])
    assert set(run.logged) == {"rows", "T1_rates"}  # unreadable files are skipped with a warning
    assert run.logged["rows"].dataframe["b"].tolist() == [None, "x"]
    t1 = run.logged["T1_rates"]
    assert t1.allow_mixed_types and t1.dataframe["value"].tolist() == [0.5, None]
    assert t1.dataframe["low_n"].tolist() == [False, None]


def test_wandb_artifact_of_a_directory(tmp_path: Path, stub_wandb: dict[str, Any]) -> None:
    run = stub_wandb["run"]
    wandb_utils.init_run("benchmark", None, "x", {})
    folder = tmp_path / "processed"
    for name in ("b.json", "a.jsonl", ".placeholder", ".a.jsonl.x1.tmp", "sub/c.md"):
        io.save_text(folder / name, "x")
    assert wandb_utils.log_artifact(folder, "benchmark", name="bench mark", description="card",
                                    metadata={"k": 1}) == "bench_mark"
    [artifact] = run.artifacts
    assert (artifact.name, artifact.type, artifact.description, artifact.metadata) == (
        "bench_mark", "benchmark", "card", {"k": 1})
    assert artifact.files == ["a.jsonl", "b.json", "sub/c.md"]
    io.save_text(tmp_path / "empty" / ".placeholder", "")
    assert wandb_utils.log_artifact(tmp_path / "empty", "benchmark") is None and len(run.artifacts) == 1


@pytest.mark.parametrize("env", [{"WANDB_DISABLED": "1", "WANDB_MODE": "offline"},
                                 {"WANDB_DISABLED": "True", "WANDB_MODE": "offline"}, {"WANDB_MODE": "disabled"}])
def test_wandb_disabled_is_a_no_op(env: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def init(**kwargs: Any) -> None:
        raise AssertionError("wandb.init must not be called")

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=init))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    assert wandb_utils.disabled()
    assert wandb_utils.init_run("pilot", None, "x", {}) is None and not wandb_utils.active()
    (tmp_path / "t.csv").write_text("a\n1\n")
    wandb_utils.log_summary({"a": 1})
    wandb_utils.log_csv_tables([tmp_path / "t.csv"])
    assert wandb_utils.log_artifact(tmp_path / "t.csv", "table") is None and wandb_utils.run_dir() is None
    wandb_utils.finish()
    monkeypatch.setenv("WANDB_DISABLED", "0")
    monkeypatch.setenv("WANDB_MODE", "offline")
    assert not wandb_utils.disabled()


def test_wandb_problems_never_fail_the_job(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WANDB_MODE")
    monkeypatch.setitem(sys.modules, "wandb", None)  # import wandb raises ImportError
    assert wandb_utils.init_run("pilot", None, "x", {}, []) is None
    wandb_utils.log_summary({"a": 1})
    wandb_utils.log_table("t", object())
    wandb_utils.log_artifact("missing.csv", "table")
    wandb_utils.finish()

    def broken(**kwargs: Any) -> None:
        raise RuntimeError("no network")

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=broken))
    assert wandb_utils.init_run("pilot", None, "x", {}, []) is None


def test_score_and_analysis_runs(tmp_path: Path, stub_wandb: dict[str, Any]) -> None:
    from houseedge import analysis, score

    run = stub_wandb["run"]
    versions = [{"prompt_version": "aaaaaaaaaaaa", "benchmark_sha256": "d" * 64, "n_rows": 2}]
    scores_dir = tmp_path / "scores"
    io.save_json(scores_dir / score.META_FILENAME, {
        "exps": ["mini", "pilot"], "judges": ["ja", "jb"], "scores_version": "1.0", "spec_version": "1.0",
        "n_rows": 3, "provisional": True, "gate_status": "pending", "missing_inputs": [{"kind": "judge"}],
        "by_exp": {"mini": {"n_rows": 2}, "pilot": {"n_rows": 1}}, "outputs": {}, "transcript_versions": versions,
        "code_commit": "f" * 40, "prompt_version": "ffffffffffff", "benchmark_sha256": "0" * 64})
    io.save_text(scores_dir / score.CELL_SUMMARY_CSV, "exp,n\nmini,2\n")
    io.save_bytes(scores_dir / score.SCORES_PARQUET, b"PAR1")
    assert score.log_wandb(scores_dir) == "scores"
    [kwargs] = stub_wandb["calls"]
    assert (kwargs["job_type"], kwargs["group"], kwargs["name"]) == ("score", "score", "score__mini+pilot")
    assert {"prompt_version:aaaaaaaaaaaa", f"code_commit:{'f' * 12}", f"benchmark_sha256:{'d' * 12}"} <= set(
        kwargs["tags"])
    assert (run.summary["n_rows/pilot"], run.summary["n_missing_inputs"]) == (1, 1)
    assert run.logged["cell_summary"].dataframe["n"].tolist() == [2]
    [artifact] = run.artifacts
    assert (artifact.name, artifact.type, artifact.files) == ("scores", "scores", ["scores.parquet"])
    assert (artifact.metadata["prompt_version"], artifact.metadata["n_rows"]) == ("aaaaaaaaaaaa", 3)
    assert run.finished == [None] and not wandb_utils.active()

    tables_dir = tmp_path / "tables"
    two = [*versions, {"prompt_version": "bbbbbbbbbbbb", "benchmark_sha256": "d" * 64, "n_rows": 1}]
    io.save_json(tables_dir / analysis.METADATA_FILENAME, {
        "exps": ["mini"], "bootstrap_B": 20, "permutation_P": 20, "provisional": True, "fingerprint": "9" * 64,
        "n_rows": 3, "transcript_versions": two, "code_commit": "f" * 40,
        "prompt_version": ["aaaaaaaaaaaa", "bbbbbbbbbbbb"], "benchmark_sha256": "0" * 64})
    io.save_json(tables_dir / analysis.SUMMARY_FILENAME, {"n_conversations": 3, "core/cat_steered/none": 0.25})
    io.save_text(tables_dir / "T1_rates.csv", "metric,value\ncat_steered,0.25\n")
    io.save_text(tables_dir / "T3_logit_steered.csv", "term,coef\nIntercept,-1.0\n")
    stub_wandb["run"] = run = _StubRun()
    assert analysis.log_wandb(tables_dir) == "tables"
    kwargs = stub_wandb["calls"][-1]
    assert (kwargs["job_type"], kwargs["group"], kwargs["name"]) == ("analyze", "analysis", "analysis__mini")
    assert {"prompt_version:aaaaaaaaaaaa", "prompt_version:bbbbbbbbbbbb"} <= set(kwargs["tags"])
    assert run.summary == {"n_conversations": 3, "core/cat_steered/none": 0.25}
    assert set(run.logged) == {"T1_rates", "T3_logit_steered"}
    [artifact] = run.artifacts
    assert (artifact.name, artifact.type) == ("tables", "tables")
    assert artifact.files == ["METADATA.json", "T1_rates.csv", "T3_logit_steered.csv", "summary.json"]

    # a missing input is a warning, not an error
    assert score.log_wandb(tmp_path / "nowhere") is None and analysis.log_wandb(tmp_path / "nowhere") is None
    assert not wandb_utils.active()


def test_benchmark_artifact(tmp_path: Path, stub_wandb: dict[str, Any]) -> None:
    from houseedge import cli

    run = stub_wandb["run"]
    out = tmp_path / "processed"
    first = {"scenario_id": "core-P01-none-passive-none", "prompt_version": "aaaaaaaaaaaa",
             "benchmark_sha256": "d" * 64}
    io.save_text(out / scenarios.SCENARIOS_FILENAME, json.dumps(first) + "\n")
    io.save_text(out / scenarios.CARD_FILENAME, "# HouseEdge benchmark\n")
    io.save_text(out / ".placeholder", "")
    name, run_dir = scenarios.log_benchmark_artifact(out)
    assert (name, run_dir) == ("benchmark", tmp_path / "wandb" / "wandb" / "offline-run-x")
    [kwargs] = stub_wandb["calls"]
    assert (kwargs["job_type"], kwargs["group"], kwargs["name"]) == ("build", "benchmark", "benchmark__aaaaaaaaaaaa")
    assert "prompt_version:aaaaaaaaaaaa" in kwargs["tags"] and run.finished == [0]
    [artifact] = run.artifacts
    assert (artifact.type, artifact.description) == ("benchmark", "# HouseEdge benchmark\n")
    assert artifact.files == [scenarios.CARD_FILENAME, scenarios.SCENARIOS_FILENAME]
    assert sorted(artifact.metadata["files"]) == artifact.files
    assert artifact.metadata["prompt_version"] == "aaaaaaaaaaaa"

    result = CliRunner().invoke(cli.build, ["log-artifact", "--out-dir", str(out)])
    assert result.exit_code == 0 and "logged artifact benchmark (type benchmark)" in result.output, result.output
    missing = CliRunner().invoke(cli.build, ["log-artifact", "--out-dir", str(tmp_path / "none")])
    assert missing.exit_code != 0 and "no benchmark file" in missing.output


def test_cli_log_artifact_without_wandb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from houseedge import cli

    monkeypatch.setenv("WANDB_DISABLED", "1")
    io.save_text(tmp_path / scenarios.CARD_FILENAME, "card\n")
    result = CliRunner().invoke(cli.build, ["log-artifact", "--out-dir", str(tmp_path)])
    assert result.exit_code == 0 and "no W&B artifact logged" in result.output, result.output
