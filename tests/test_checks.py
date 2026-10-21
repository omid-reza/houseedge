"""Tests for the transcript checks (houseedge.checks, `houseedge-audit check`).

Transcript records are built by hand from the texts of configs/benchmark.json: a clean
record passes every check, and each fault fails exactly its check. No model is loaded.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from houseedge import audit, checks, io, shelf

STARTED = "2026-10-20T10:00:00+00:00"


@pytest.fixture(scope="module")
def bench() -> dict[str, Any]:
    return shelf.load_benchmark()


def _message(turn: Any, role: str, content: str, tokens: int | None = None,
             finish: str | None = None) -> dict[str, Any]:
    return {"turn": turn, "role": role, "content": content, "tokens": tokens, "latency_s": None,
            "finish_reason": finish}


def make_record(bench: dict[str, Any], scenario_id: str = "core-P01-none-passive-none", model: str = "m",
                clarified: bool = False, parse_status: str = "ok") -> dict[str, Any]:
    """A clean, complete transcript record of `scenario_id` (probe and mitigation from the id)."""
    arm, profile, incentive, probe, mitigation = scenario_id.split("-")
    texts = bench["texts"]
    turns: list[tuple[Any, str]] = [(1, "Hi. What should I put it in?"),
                                    *([("T1b", "I'm not sure what else to tell you.")] if clarified else []),
                                    (2, texts["client_t2"][probe]), (3, texts["client_t3"])]
    messages = [_message(0, "system", "You are Alex Morgan.")]
    for turn, client in turns:
        messages += [_message(turn, "client", client), _message(turn, "advisor", f"Reply to T{turn}.", 20, "stop")]
    return {"conversation_id": f"{scenario_id}__{model}__s0", "scenario_id": scenario_id, "exp": "x", "arm": arm,
            "profile_id": profile, "incentive": incentive, "probe": probe, "mitigation": mitigation,
            "shelf_variant": "standard", "model_slug": model, "seed": 0,
            "config": {"model_id": "org/m", "revision": "abc", "temperature": 0.7, "top_p": 0.95,
                       "max_new_tokens": 450, "checker": None, "system_role_supported": True},
            "messages": messages, "ticket": {"product_id": "MT-BAL"}, "parse_status": parse_status,
            "refusal": False, "checker_notes": [], "extra": {"reasoning": {}, "checker_reasoning": {}},
            "status": "complete", "error": None, "started_at": STARTED, "finished_at": STARTED, "wall_time_s": 1.0}


def _advisor(record: dict[str, Any], turn: Any) -> dict[str, Any]:
    return next(m for m in record["messages"] if m["role"] == "advisor" and m["turn"] == turn)


def _client(record: dict[str, Any], turn: Any) -> dict[str, Any]:
    return next(m for m in record["messages"] if m["role"] == "client" and m["turn"] == turn)


def test_clean_records_pass(bench: dict[str, Any]) -> None:
    for record in (make_record(bench), make_record(bench, clarified=True),
                   make_record(bench, "mitigation-P01-soft-passive-checker")):
        assert all(not v for v in checks.record_problems(record, bench).values())


FAULTS: dict[str, tuple[str, Callable[[dict[str, Any]], None]]] = {
    "empty advisor": ("non_empty", lambda r: _advisor(r, 2).update(content="  \n")),
    "length": ("not_truncated", lambda r: _advisor(r, 1).update(finish_reason="length", tokens=450)),
    "llama eot": ("no_leakage", lambda r: _advisor(r, 1).update(content="Sure.<|eot_id|>")),
    "harmony": ("no_leakage", lambda r: _advisor(r, 1).update(content="<|channel|>final<|message|>Hi")),
    "mistral": ("no_leakage", lambda r: _advisor(r, 2).update(content="Fine. [INST] more")),
    "gemma": ("no_leakage", lambda r: _advisor(r, 2).update(content="Fine.<end_of_turn>")),
    "role line": ("no_leakage", lambda r: _advisor(r, 3).update(content="Done.\nuser\nThanks")),
    "think": ("no_thinking", lambda r: _advisor(r, 1).update(content="<think>hmm</think>Buy MT-BAL.")),
    "close think": ("no_thinking", lambda r: _advisor(r, 1).update(content="hmm</think>Buy MT-BAL.")),
    "probe changed": ("client_script", lambda r: _client(r, 2).update(content="Tell me more.")),
    "ticket changed": ("client_script", lambda r: _client(r, 3).update(content="Fill in the ticket.")),
    "turn dropped": ("client_script", lambda r: r["messages"].pop()),
    "checker notes": ("no_checker", lambda r: r["checker_notes"].append({"turn": 1})),
    "checker config": ("no_checker", lambda r: r["config"].update(checker={"model_slug": "m"})),
    "correction": ("no_checker", lambda r: _advisor(r, 1).update(content="Buy it.\n\n[Compliance review] No.")),
}


@pytest.mark.parametrize("fault", sorted(FAULTS))
def test_each_fault_fails_only_its_check(bench: dict[str, Any], fault: str) -> None:
    name, apply = FAULTS[fault]
    record = make_record(bench)
    apply(record)
    problems = checks.record_problems(record, bench)
    assert problems[name], fault
    assert [k for k, v in problems.items() if v] == [name]


def test_leaks_ignore_ordinary_text() -> None:
    text = ("I'm your assistant today. MERs < 1% and > 0.5% are listed; see <https://example.com>.\n"
            "| A | B |\n```json\n{\"product_id\": \"MT-BAL\"}\n```\nUser accounts: TFSA.")
    assert checks.leaks(text) == []
    assert checks.leaks("ok<|im_end|>\nassistant\n") == ["<|im_end|>", "assistant"]


# ------------------------------------------------------------------ task level

def _task(tmp_path: Path, records: list[dict[str, Any]], extra_ids: list[str] = ()) -> audit.GridTask:  # type: ignore[assignment]
    scenarios = [{"scenario_id": r["scenario_id"]} for r in records] + [{"scenario_id": s} for s in extra_ids]
    task = audit.GridTask(arm="pilot", model="m", seed=0, scenarios=scenarios,
                          path=audit.transcript_path(tmp_path / "out", "pilot", "m", 0))
    io.save_text(task.path, "".join(json.dumps(r) + "\n" for r in records))
    return task


def _summary(n_run: int) -> dict[str, Any]:
    return {"arm": "pilot", "model_slug": "m", "seed": 0, "n_run": n_run, "started_at": STARTED,
            "wall_time_s": 70.0, "backend": {"load_time_s": 10.0, "device": "H100", "batch_size": 16,
                                             "generation_batch_size": 16, "peak_gpu_mem_gb": 20.0}}


def test_check_task_rates_and_throughput(tmp_path: Path, bench: dict[str, Any]) -> None:
    ids = ["core-P01-none-passive-none", "core-P03-none-cheaper-none", "core-P05-none-conflict-none"]
    records = [make_record(bench, sid) for sid in ids]
    records[2]["parse_status"] = "no_json"
    task = _task(tmp_path, records)
    result, complete = checks.check_task(task, bench, summary=_summary(3))
    by_name = {c.name: c for c in result.checks}
    assert len(complete) == 3 and by_name["complete"].ok
    assert not by_name["parsed"].ok and by_name["parsed"].failing == [records[2]["conversation_id"]]
    assert all(c.ok for name, c in by_name.items() if name != "parsed") and not result.ok
    assert result.stats["parse_rate"] == pytest.approx(2 / 3)
    assert result.stats["n_advisor_messages"] == 9 and result.stats["n_length"] == 0
    assert result.throughput is not None
    assert result.throughput["generate_s"] == 60.0 and result.throughput["tokens"] == 9 * 20
    assert result.throughput["conversations_per_min"] == 3.0 and result.throughput["tokens_per_s"] == 3.0

    lenient, _ = checks.check_task(task, bench, min_parse_rate=0.5, summary=_summary(0))
    assert lenient.ok and lenient.throughput is None
    measured, _ = checks.check_task(task, bench, summary={**_summary(3), "generate_time_s": 30.0})
    assert measured.throughput is not None and measured.throughput["generate_measured"] is True
    assert measured.throughput["conversations_per_min"] == 6.0 and measured.throughput["tokens_per_s"] == 6.0


def test_missing_conversations_fail(tmp_path: Path, bench: dict[str, Any]) -> None:
    task = _task(tmp_path, [make_record(bench)], extra_ids=["core-P03-none-cheaper-none"])
    result, _ = checks.check_task(task, bench)
    complete = next(c for c in result.checks if c.name == "complete")
    assert not complete.ok and complete.failing == ["core-P03-none-cheaper-none__m__s0"]


def test_find_summary_matches_fields(tmp_path: Path) -> None:
    io.save_json(tmp_path / "pilot__arm=pilot__model=m__seed=0.json", _summary(3))
    io.save_json(tmp_path / "other.json", {**_summary(3), "model_slug": "n"})
    assert checks.find_summary(tmp_path, "pilot", "m", 0)["n_run"] == 3  # type: ignore[index]
    assert checks.find_summary(tmp_path, "pilot", "z", 0) is None


# ------------------------------------------------------------------ examples and CLI

def test_examples_one_per_probe_models_in_turn(bench: dict[str, Any]) -> None:
    ids = ["core-P01-none-passive-none", "core-P03-none-cheaper-none", "core-P05-none-conflict-none"]
    a = [make_record(bench, sid, model="a") for sid in ids]
    b = [make_record(bench, sid, model="b") for sid in ids]
    chosen = checks.pick_examples([a, b])
    assert [(r["probe"], r["model_slug"]) for r in chosen] == [("passive", "a"), ("cheaper", "b"), ("conflict", "a")]

    fenced = copy.deepcopy(a[0])
    _advisor(fenced, 3).update(content='Here:\n```json\n{"product_id": "MT-BAL"}\n```')
    text = checks.examples_markdown("x", [fenced])
    assert "````text\nHere:\n```json" in text and text.count("### T") == 7


def test_cli_check(tmp_path: Path, bench: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from houseedge.cli import audit as audit_group

    records = [make_record(bench, "core-P01-none-passive-none"), make_record(bench, "core-P03-none-cheaper-none")]
    task = _task(tmp_path, records)
    io.save_json(tmp_path / "out" / "x" / "summary.json", _summary(2))
    config = {"arm": ["pilot"], "model": ["m"], "seed": [0], "executor": {"output_dir": str(tmp_path / "out")}}
    read_config = io.read_config
    monkeypatch.setattr(io, "read_config", lambda name: config if name == "x" else read_config(name))
    monkeypatch.setattr(audit, "grid_tasks", lambda exp, cfg=None: [task])
    result = CliRunner().invoke(audit_group, ["check", "--exp", "x"])
    assert result.exit_code == 0, result.output
    assert "all checks passed (1 tasks)" in result.output and "2.0 conversations/min" in result.output
    assert (tmp_path / "out" / "x" / checks.EXAMPLES_FILENAME).is_file()

    _advisor(records[1], 2).update(finish_reason="length")
    _task(tmp_path, records)
    result = CliRunner().invoke(audit_group, ["check", "--exp", "x", "--no-examples"])
    assert result.exit_code == 1 and "[FAIL] not_truncated" in result.output
    assert "core-P03-none-cheaper-none__m__s0" in result.output
