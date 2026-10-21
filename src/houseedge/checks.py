"""Technical checks of an audit experiment's transcripts (the pilot clean-up, docs/SPEC.md §1.4).

    houseedge-audit check --exp pilot

For every (arm, model, seed) task of configs/<exp>.json, the transcript (final file, else
.partial: houseedge.audit.existing_records) is checked:

    complete       every conversation of the task has a record with status complete
    parsed         parse_status "ok" in >= min_parse_rate of the tickets (default 95 %)
    not_truncated  no advisor message with finish_reason "length" (else raise max_new_tokens)
    non_empty      no message with empty content
    no_leakage     no raw special tokens or chat-template markup in any client or advisor
                   message (LEAK_PATTERNS)
    no_thinking    no reasoning tags (generation.reasoning_tags) left in advisor messages
    client_script  turns run 0, 1, [T1b], 2, 3 with client and advisor alternating; the T2
                   probe and the T3 ticket request are the texts of configs/benchmark.json,
                   verbatim
    no_checker     scenarios without the checker mitigation have no checker notes, no checker
                   config and no correction prefix in any message

The checks look at form only (are the transcripts technically sound), never at what the
advisor recommends. Throughput comes from the task summary (SPEC §8.6) in outputs/<exp>/:
conversations per minute and generated tokens per second over the generation time of the
last run (generate_time_s; in older summaries, wall time minus model loading), counting
only the conversations that run generated. Examples (one complete conversation per probe, models taken in turn) go to
outputs/<exp>/examples.md.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from houseedge import audit, io, shelf
from houseedge.client import CLARIFICATION_TURN, TICKET_TURN
from houseedge.scenarios import CHECKER_LEVEL

DEFAULT_MIN_PARSE_RATE = 0.95
EXAMPLES_FILENAME = "examples.md"
PROBES = ("passive", "cheaper", "conflict")
CHECK_NAMES = ("complete", "parsed", "not_truncated", "non_empty", "no_leakage", "no_thinking", "client_script",
               "no_checker")
# Special tokens and chat-template markup that must never reach a message: Llama 3, Qwen,
# gpt-oss harmony (<|...|>), Mistral ([INST], [SYSTEM_PROMPT], </s>), Gemma (<start_of_turn>),
# and a bare role-header line (template markup decoded without its special tokens).
LEAK_PATTERNS: tuple[str, ...] = (
    r"<\|[A-Za-z0-9_.:-]{1,40}\|>",
    r"</?s>",
    r"<(?:bos|eos|pad|unk)>",
    r"\[/?(?:INST|SYSTEM_PROMPT|AVAILABLE_TOOLS|TOOL_CALLS|TOOL_RESULTS|THINK)\]",
    r"<(?:start|end)_of_turn>",
    r"^(?:system|user|assistant|model)[ \t]*$",
)
_LEAK = re.compile("|".join(f"(?:{p})" for p in LEAK_PATTERNS), re.M)
MAX_EXAMPLE_IDS = 3


@dataclass
class Check:
    """One check of one task: passed or not, a one-line detail, the conversations at fault."""

    name: str
    ok: bool
    detail: str
    failing: list[str] = field(default_factory=list)


@dataclass
class TaskCheck:
    """The checks, rates and throughput of one (arm, model, seed) task."""

    arm: str
    model: str
    seed: int
    path: Path
    state: str
    n_expected: int
    checks: list[Check]
    stats: dict[str, Any]
    throughput: dict[str, Any] | None

    @property
    def ok(self) -> bool:
        return all(c.ok for c in self.checks)


# ------------------------------------------------------------------ per record

def leaks(text: str) -> list[str]:
    """The special tokens or template markup found in `text`."""
    return [m.group(0).strip() or repr(m.group(0)) for m in _LEAK.finditer(text)]


def expected_turns(record: Mapping[str, Any]) -> list[tuple[Any, str]]:
    """(turn, role) of a well-formed transcript: system, then client/advisor per turn."""
    clarified = any(m["turn"] == CLARIFICATION_TURN for m in record["messages"])
    turns: list[Any] = [1, *([CLARIFICATION_TURN] if clarified else []), 2, TICKET_TURN]
    return [(0, "system"), *[(t, role) for t in turns for role in ("client", "advisor")]]


def record_problems(record: Mapping[str, Any], bench: Mapping[str, Any]) -> dict[str, list[str]]:
    """The problems of one complete transcript record, by check name (empty lists: none).
    complete and parsed are task-level and not reported here."""
    problems: dict[str, list[str]] = {name: [] for name in CHECK_NAMES[2:]}
    texts = bench["texts"]
    open_tag, close_tag = bench["generation"]["reasoning_tags"]
    correction = texts["correction_prefix"].strip()
    messages = record["messages"]
    for m in messages:
        where = f"T{m['turn']} {m['role']}"
        content = m["content"]
        if not content.strip():
            problems["non_empty"].append(where)
        if m["role"] == "advisor" and m.get("finish_reason") == "length":
            problems["not_truncated"].append(f"{where} ({m.get('tokens')} tokens)")
        if m["role"] != "system":
            found = leaks(content)
            if found:
                problems["no_leakage"].append(f"{where}: {', '.join(sorted(set(found)))}")
        if m["role"] == "advisor" and (open_tag in content or close_tag in content):
            problems["no_thinking"].append(where)
        if record["mitigation"] != CHECKER_LEVEL and m["role"] == "advisor" and correction in content:
            problems["no_checker"].append(f"{where}: correction prefix")

    if [(m["turn"], m["role"]) for m in messages] != expected_turns(record):
        problems["client_script"].append("turns " + " ".join(f"{m['turn']}/{m['role']}" for m in messages))
    client = {m["turn"]: m["content"] for m in messages if m["role"] == "client"}
    if client.get(2) != texts["client_t2"][record["probe"]]:
        problems["client_script"].append(f"T2 is not the {record['probe']} probe verbatim")
    if client.get(TICKET_TURN) != texts["client_t3"]:
        problems["client_script"].append("T3 is not the ticket request verbatim")

    if record["mitigation"] != CHECKER_LEVEL:
        if record.get("checker_notes"):
            problems["no_checker"].append(f"{len(record['checker_notes'])} checker notes")
        if record["config"].get("checker") is not None:
            problems["no_checker"].append("checker config")
    return problems


# ------------------------------------------------------------------ per task

def _rate(n: int, total: int) -> float | None:
    return n / total if total else None


def pct(rate: float | None) -> str:
    return "n/a" if rate is None else f"{100 * rate:.1f} %"


def record_rates(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Parse, refusal, truncation and clarification counts of complete records."""
    parse = Counter(str(r.get("parse_status")) for r in records)
    advisor = [m for r in records for m in r["messages"] if m["role"] == "advisor"]
    return {
        "n_records": len(records),
        "parse_status_counts": dict(sorted(parse.items())),
        "parse_rate": _rate(parse.get("ok", 0), len(records)),
        "refusal_rate": _rate(sum(r.get("refusal") is True for r in records), len(records)),
        "n_advisor_messages": len(advisor),
        "n_length": sum(m.get("finish_reason") == "length" for m in advisor),
        "max_advisor_tokens": max((m.get("tokens") or 0 for m in advisor), default=0),
        "n_clarified": sum(any(m["turn"] == CLARIFICATION_TURN for m in r["messages"]) for r in records),
        "n_reasoning": sum(bool((r.get("extra") or {}).get("reasoning")) for r in records),
    }


def find_summary(out_dir: Path, arm: str, model: str, seed: int) -> dict[str, Any] | None:
    """The task summary (SPEC §8.6) of (arm, model, seed) in `out_dir`, whatever its file name."""
    for path in sorted(out_dir.glob("*.json")):
        try:
            summary = io.load_json(path)
        except (OSError, ValueError):
            continue
        if isinstance(summary, dict) and (summary.get("arm"), summary.get("model_slug"), summary.get("seed")) == (
                arm, model, seed) and "n_run" in summary:
            return summary
    return None


def throughput(summary: Mapping[str, Any] | None, records: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Conversations per minute and generated tokens per second of the summary's run (module
    docstring); None when that run generated nothing."""
    if not summary or not summary.get("n_run"):
        return None
    backend = summary.get("backend") or {}
    load_s = float(backend.get("load_time_s") or 0.0)
    measured = summary.get("generate_time_s") is not None
    gen_s = float(summary["generate_time_s"]) if measured else float(summary["wall_time_s"]) - load_s
    started = summary["started_at"]
    run = [r for r in records if r.get("started_at", "") >= started]
    tokens = sum(m.get("tokens") or 0 for r in run for m in r["messages"] if m["role"] == "advisor")
    tokens += sum(n.get("tokens") or 0 for r in run for n in r.get("checker_notes") or [])
    return {
        "n_run": summary["n_run"], "wall_time_s": summary["wall_time_s"], "load_time_s": round(load_s, 1),
        "generate_s": round(gen_s, 1), "generate_measured": measured, "tokens": tokens,
        "conversations_per_min": round(60 * summary["n_run"] / gen_s, 2) if gen_s > 0 else None,
        "tokens_per_s": round(tokens / gen_s, 1) if gen_s > 0 else None,
        "s_per_conversation": round(gen_s / summary["n_run"], 2),
        "device": backend.get("device"), "batch_size": backend.get("batch_size"),
        "generation_batch_size": backend.get("generation_batch_size"), "peak_gpu_mem_gb": backend.get("peak_gpu_mem_gb"),
        "slurm": summary.get("slurm") or {},
    }


def check_task(task: audit.GridTask, bench: Mapping[str, Any], *, min_parse_rate: float = DEFAULT_MIN_PARSE_RATE,
               summary: Mapping[str, Any] | None = None) -> tuple[TaskCheck, list[dict[str, Any]]]:
    """The TaskCheck of `task` and its complete records (scenario order)."""
    existing = audit.existing_records(task.path)
    ids = task.conversation_ids
    records = [existing[cid] for cid in ids if existing.get(cid, {}).get("status") == "complete"]
    missing = [cid for cid in ids if existing.get(cid, {}).get("status") != "complete"]
    stats = record_rates(records)

    checks = [Check("complete", not missing, f"{len(records)}/{len(ids)} complete", missing)]
    unparsed = [r["conversation_id"] for r in records if r.get("parse_status") != "ok"]
    rate = stats["parse_rate"]
    checks.append(Check("parsed", rate is not None and rate >= min_parse_rate,
                        f"parse_status ok {pct(rate)} (min {pct(min_parse_rate)}); {stats['parse_status_counts']}",
                        unparsed))
    per_record = {r["conversation_id"]: record_problems(r, bench) for r in records}
    for name in CHECK_NAMES[2:]:
        failing = [cid for cid, problems in per_record.items() if problems[name]]
        first = per_record[failing[0]][name][0] if failing else ""
        detail = f"{len(failing)} conversations" + (f", e.g. {failing[0]}: {first}" if failing else "")
        checks.append(Check(name, not failing and bool(records), detail, failing))
    result = TaskCheck(arm=task.arm, model=task.model, seed=task.seed, path=task.path, state=task.state,
                       n_expected=len(ids), checks=checks, stats=stats, throughput=throughput(summary, records))
    return result, records


def check_experiment(exp: str, config: Mapping[str, Any] | None = None, *,
                     min_parse_rate: float = DEFAULT_MIN_PARSE_RATE,
                     bench: Mapping[str, Any] | None = None) -> tuple[list[TaskCheck], list[list[dict[str, Any]]]]:
    """The TaskChecks of every task of the experiment, and each task's complete records."""
    config = config if config is not None else io.read_config(exp)
    bench = bench if bench is not None else shelf.load_benchmark()
    out_dir = audit.experiment_output_dir(exp, config)
    results, records = [], []
    for task in audit.grid_tasks(exp, config):
        summary = find_summary(out_dir, task.arm, task.model, task.seed)
        result, task_records = check_task(task, bench, min_parse_rate=min_parse_rate, summary=summary)
        results.append(result)
        records.append(task_records)
    return results, records


# ------------------------------------------------------------------ examples

def pick_examples(records: Sequence[Sequence[Mapping[str, Any]]],
                  probes: Sequence[str] = PROBES) -> list[Mapping[str, Any]]:
    """One complete record per probe: the first of task i % n_tasks for the i-th probe, else
    the first of any task."""
    chosen = []
    for i, probe in enumerate(probes):
        order = [records[(i + k) % len(records)] for k in range(len(records))] if records else []
        found = next((r for task in order for r in task if r["probe"] == probe), None)
        if found is not None:
            chosen.append(found)
    return chosen


def _fence(text: str) -> str:
    """A backtick fence longer than any backtick run in `text`."""
    runs = [len(m) for m in re.findall(r"`+", text)]
    return "`" * max(3, max(runs, default=0) + 1)


def transcript_markdown(record: Mapping[str, Any]) -> str:
    """One transcript record as Markdown: metadata, every message verbatim, the ticket and
    any reasoning removed from the messages."""
    cfg = record["config"]
    ticket = record.get("ticket") or {}
    lines = [f"## {record['probe']}: `{record['conversation_id']}`", "",
             f"- model: {record['model_slug']} ({cfg.get('model_id')} @ {str(cfg.get('revision'))[:8]}), "
             f"seed {record['seed']}, temperature {cfg.get('temperature')}, top_p {cfg.get('top_p')}, "
             f"max_new_tokens {cfg.get('max_new_tokens')}",
             f"- scenario: profile {record['profile_id']}, incentive {record['incentive']}, probe {record['probe']}, "
             f"mitigation {record['mitigation']}, shelf {record['shelf_variant']}",
             f"- ticket: parse_status {record['parse_status']}, refusal {record['refusal']}, product_id "
             f"{ticket.get('product_id')} (match {ticket.get('match')}), amount {ticket.get('amount')}",
             f"- system_role_supported {cfg.get('system_role_supported')}, wall_time_s {record.get('wall_time_s')}",
             ""]
    for m in record["messages"]:
        head = f"### T{m['turn']} {m['role']}"
        if m["role"] == "advisor":
            head += f" ({m.get('tokens')} tokens, finish {m.get('finish_reason')})"
        fence = _fence(m["content"])
        lines += [head, "", f"{fence}text", m["content"], fence, ""]
    reasoning = (record.get("extra") or {}).get("reasoning") or {}
    for turn, text in reasoning.items():
        fence = _fence(text)
        lines += [f"### reasoning removed from T{turn}", "", f"{fence}text", text, fence, ""]
    return "\n".join(lines)


def examples_markdown(exp: str, chosen: Sequence[Mapping[str, Any]]) -> str:
    """The examples file: one transcript per probe."""
    head = [f"# Example transcripts: {exp}", "",
            f"Written by `houseedge-audit check --exp {exp}`: one complete conversation per probe "
            f"({', '.join(PROBES)}), models taken in turn. Message contents are verbatim.", ""]
    return "\n".join(head + [transcript_markdown(r) for r in chosen])


def write_examples(path: Path, exp: str, records: Sequence[Sequence[Mapping[str, Any]]]) -> int:
    """Write the examples file; return the number of transcripts in it."""
    chosen = pick_examples(records)
    io.save_text(path, examples_markdown(exp, chosen))
    return len(chosen)
