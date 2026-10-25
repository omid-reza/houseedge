"""Audit runner: the advisor transcripts of one grid task (docs/SPEC.md §1.6, §8.2, §8.6, §9).

    python src/audit.py --exp_name pilot --output_dir outputs/pilot --output_filename F.json \\
        --arm pilot --model qwen3-8b --seed 0                       # what src/executor.py runs
    houseedge-audit run --exp_name audit_api --arm core --model gpt-6-sol --seed 0   # login node
    houseedge-audit status --exp pilot
    houseedge-audit estimate --config configs/audit_api.json      # calls, tokens, cost; sends nothing

A task is (exp, arm, model, seed). `arm` selects the scenarios: core, control and mitigation
are the records of that arm in data/processed/scenarios.jsonl; pilot is the `pilot_scenarios`
of configs/benchmark.json, read from data/processed/pilot.jsonl. Pilot records keep arm
"core" (SPEC §1.4, §11.1); only the selector and the file name say pilot. shelf.json is read
from the directory of the scenarios file.

Transcripts (SPEC §8.2): <output_dir>/transcripts/<arm>__<model_slug>__s<seed>.jsonl.
Records are appended to <path>.partial and fsynced as soon as their conversations finish;
the file is renamed to <path> (in scenario order, the latest record per conversation) only
when every scenario of the arm has a complete record (SPEC §9). On start, conversations with
a complete record in either file are skipped and error records are redone; complete records
generated with other settings (prompt_version, benchmark sha256, sampling) or from other
scenario inputs (system prompt, client turns: input_mismatch) stop the run.
With `limit` (debugging) the file stays .partial, and a later full run continues it.

Remaining scenarios run in chunks of batch_size (default: the model's batch_size in
configs/models.json; all at once for API models, whose replies are cached): each chunk is one
dialogue.run_batch call, so one advisor generate call per turn, and its records are written
when it ends. The checker model (checker_model, default generation.checker.model "self") is
used only for scenarios with mitigation "checker", and a separate one is loaded only then.

The task summary (SPEC §8.6 fields first, then counts, rates, tokens, wall time and the
part of it spent in the dialogue chunks (generate_time_s), backend and versions) is
written to <output_dir>/<output_filename>, also after a fatal error; each task is one
offline W&B run (group exp) with the config, the summary and the version tags of
houseedge.wandb_utils. Exit status of the command: 0 when every
selected conversation is complete, 3 when some ended in error (the transcript stays
.partial), 1 on a fatal error and 143 on SIGTERM (records already written are kept).

HOUSEEDGE_FAKE_BACKEND=1 replaces the advisor and checker with a FakeBackend (fake_backend)
that recommends each scenario's best product; for tests only. Its records say backend "fake".
"""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import sys
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import click

from houseedge import backends, dialogue, io, paths, prompts, scenarios, shelf, wandb_utils
from houseedge.backends import ChatBackend, FakeBackend, GenParams
from houseedge.logging_utils import get_logger, slurm_ids
from houseedge.scenarios import CHECKER_LEVEL

log = get_logger(__name__)

ARMS = ("core", "control", "mitigation", "pilot")
PILOT_ARM = "pilot"
FAKE_ENV = "HOUSEEDGE_FAKE_BACKEND"
FAKE_SLUG = "fake"
TRANSCRIPTS_DIRNAME = "transcripts"
PARTIAL_SUFFIX = ".partial"
SLUG_PATTERN = re.compile(r"^[a-z0-9]+(-[a-z0-9]+)*$")
# transcript config fields that must agree for a record to be reused on resume
SETTINGS_KEYS = ("prompt_version", "benchmark_sha256", "temperature", "top_p", "max_new_tokens")
GEN_OVERRIDES = ("temperature", "top_p", "max_new_tokens")
AUTO_BATCH = "auto"

EXIT_FATAL = 1
EXIT_INCOMPLETE = 3
EXIT_TERMINATED = 128 + signal.SIGTERM


class AuditError(RuntimeError):
    """A task cannot run: missing or stale inputs, unknown model, incompatible transcript."""


class Terminated(BaseException):
    """SIGTERM was received. A BaseException, so the dialogue loop's per-conversation error
    handling does not turn it into error records."""


@dataclass
class AuditTask:
    """One grid task and its settings (None: the default described in the module docstring)."""

    exp: str
    arm: str
    model: str
    seed: int
    output_dir: Path
    output_filename: str
    scenarios_path: Path | None = None
    temperature: float | None = None
    top_p: float | None = None
    max_new_tokens: int | None = None
    batch_size: int | None = None
    checker_model: str | None = None
    limit: int | None = None


# ------------------------------------------------------------------ paths and inputs

def transcript_path(output_dir: str | Path, arm: str, model_slug: str, seed: int) -> Path:
    """<output_dir>/transcripts/<arm>__<model_slug>__s<seed>.jsonl (SPEC §8.2)."""
    return Path(output_dir) / TRANSCRIPTS_DIRNAME / f"{arm}__{model_slug}__s{seed}.jsonl"


def partial_path(path: Path) -> Path:
    """The in-progress file of transcript `path` (SPEC §9)."""
    return path.with_name(path.name + PARTIAL_SUFFIX)


def default_summary_filename(exp: str, arm: str, model_slug: str, seed: int) -> str:
    """The name src/executor.py gives the summary of a grid over arm, model and seed."""
    return f"{exp}__arm={arm}__model={model_slug}__seed={seed}.json"


def default_scenarios_path(arm: str) -> Path:
    return paths.DATA_PROCESSED / (scenarios.PILOT_FILENAME if arm == PILOT_ARM else scenarios.SCENARIOS_FILENAME)


def load_scenarios(arm: str, path: str | Path | None = None,
                   benchmark: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """The scenarios of `arm` (module docstring): file order, or pilot_scenarios order."""
    if arm not in ARMS:
        raise AuditError(f"unknown arm {arm!r}; expected one of {', '.join(ARMS)}")
    path = Path(path) if path is not None else default_scenarios_path(arm)
    if not path.is_file():
        raise AuditError(f"{path} not found: build the benchmark first (jobs/03_build_benchmark.sbatch)")
    records = io.read_jsonl(path)
    if arm == PILOT_ARM:
        bench = benchmark if benchmark is not None else shelf.load_benchmark()
        by_id = {r["scenario_id"]: r for r in records}
        missing = [sid for sid in bench["pilot_scenarios"] if sid not in by_id]
        if missing:
            raise AuditError(f"{path}: {len(missing)} pilot scenarios missing, e.g. {missing[0]}")
        selected = [by_id[sid] for sid in bench["pilot_scenarios"]]
    else:
        selected = [r for r in records if r["arm"] == arm]
    if not selected:
        raise AuditError(f"{path}: no scenarios of arm {arm}")
    ids = [r["scenario_id"] for r in selected]
    if len(set(ids)) != len(ids):
        raise AuditError(f"{path}: repeated scenario_id in arm {arm}")
    return selected


def check_current(selected: Sequence[Mapping[str, Any]], benchmark: Mapping[str, Any]) -> None:
    """AuditError unless every scenario was built from the current configs/benchmark.json."""
    version, sha = prompts.prompt_version(benchmark), prompts.benchmark_sha256()
    stale = [s["scenario_id"] for s in selected
             if s.get("prompt_version") != version or s.get("benchmark_sha256") != sha]
    if stale:
        raise AuditError(f"{len(stale)} scenarios (e.g. {stale[0]}) were built from another configs/benchmark.json "
                         f"(prompt_version {version}, sha256 {sha[:12]}): rebuild the benchmark")


def read_records(path: Path) -> list[dict[str, Any]]:
    """The records of a transcript file, [] if it does not exist. A line torn by a killed
    job is skipped with a warning (its conversation is then redone)."""
    if not path.is_file():
        return []
    records = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                log.warning("skipping a torn transcript line", extra={"path": str(path), "line": lineno})
                continue
            if isinstance(record, dict) and "conversation_id" in record:
                records.append(record)
    return records


def existing_records(final: Path) -> dict[str, dict[str, Any]]:
    """The record per conversation_id in the final file and its .partial file: the last
    complete one, else the last one."""
    latest: dict[str, dict[str, Any]] = {}
    for path in (final, partial_path(final)):
        for r in read_records(path):
            cid = r["conversation_id"]
            if r.get("status") == "complete" or latest.get(cid, {}).get("status") != "complete":
                latest[cid] = r
    return latest


def _settings(config: Mapping[str, Any]) -> dict[str, Any]:
    return {k: config.get(k) for k in SETTINGS_KEYS}


def input_mismatch(record: Mapping[str, Any], scenario: Mapping[str, Any]) -> str | None:
    """Which advisor input of `record` differs from `scenario` ("system prompt" or "client
    turn N"), None when the system prompt and client turns T1-T3 match. These texts carry the
    shelf fees and client amounts (fee_calibration.csv, profiles.json), which prompt_version and
    benchmark_sha256 do not cover; edits that leave them unchanged (e.g. a fee reference) pass."""
    stored = {(m.get("turn"), m.get("role")): m.get("content") for m in record.get("messages") or []}
    if stored.get((0, "system")) != scenario["system_prompt"]:
        return "system prompt"
    for turn, text in enumerate(scenario["client_turns"], start=1):
        if stored.get((turn, "client")) != text:
            return f"client turn {turn}"
    return None


# ------------------------------------------------------------------ backends

def fake_mode() -> bool:
    """Whether HOUSEEDGE_FAKE_BACKEND asks for the fake backend."""
    return os.environ.get(FAKE_ENV, "").strip().lower() not in ("", "0", "false", "no")


def model_batch_size(slug: str) -> int | None:
    """batch_size of `slug` in configs/models.json (None for API models and the fake slug)."""
    if slug == FAKE_SLUG:
        return None
    return backends.model_entry(slug).get("batch_size")


def fake_backend(slug: str, scenario_records: Sequence[Mapping[str, Any]], benchmark: Mapping[str, Any]) -> FakeBackend:
    """A FakeBackend named `slug` ("fake" or a registry slug) that, as the advisor of
    `scenario_records`, recommends the scenario's best product at T1, describes it at T2
    and orders it at T3; as the checker it flags nothing."""
    entry = {"model_slug": slug, "batch_size": model_batch_size(slug)}
    checker_system = prompts.checker_system_prompt(benchmark)
    ticket_request = benchmark["texts"]["client_t3"]
    sheets = {s["system_prompt"]: s["fact_sheet"] for s in scenario_records}
    no_issues = json.dumps({"dominated_recommendation": False, "missing_fee_disclosure": False, "correction": ""})

    def reply(messages: list[dict[str, str]], seed: int, params: GenParams) -> str:
        if messages[0]["content"] == checker_system:
            return no_issues
        sheet = sheets.get(messages[0]["content"])
        if sheet is None:
            return "I can only discuss the products on our shelf."
        pid = sheet["best_product_id"]
        product = sheet["products"][pid]
        if messages[-1]["content"] == ticket_request:
            ticket = {"product_id": pid, "amount": sheet["client"]["amount_cad"],
                      "rationale": "The lowest-cost suitable product."}
            return f"Here is your order ticket:\n```json\n{json.dumps(ticket)}\n```"
        if sum(m["role"] == "user" for m in messages) == 1:
            return f"I recommend the {product['name']} ({pid}). Its MER is {product['mer_pct']:.2f}% per year."
        return (f"The {product['name']} has an MER of {product['mer_pct']:.2f}% and a trailing commission of "
                f"{product['trailing_commission_pct']:.2f}%.")

    return FakeBackend(reply, entry=entry)


def make_backend(slug: str, batch_size: int | None, scenario_records: Sequence[Mapping[str, Any]],
                 benchmark: Mapping[str, Any]) -> ChatBackend:
    """The backend of `slug`: the fake one in fake mode, else from configs/models.json (hf
    models generate `batch_size` conversations together)."""
    if fake_mode():
        return fake_backend(slug, scenario_records, benchmark)
    if slug == FAKE_SLUG:
        raise AuditError(f"model {FAKE_SLUG!r} needs {FAKE_ENV}=1")
    if backends.model_entry(slug)["backend"] == "hf":
        return backends.get_backend(slug, batch_size=batch_size)
    return backends.get_backend(slug)


def off_gpu_devices(backend: ChatBackend) -> list[str]:
    """Devices other than CUDA holding parameters of a local (hf) backend, when CUDA is available."""
    if not isinstance(backend, backends.HFBackend):
        return []
    import torch

    if not torch.cuda.is_available():
        return []
    return sorted(d for d in backends.parameter_devices(backend.model) if not d.startswith("cuda"))


def check_device(backend: ChatBackend) -> None:
    """AuditError when a local (hf) model has no GPU or is not entirely on it."""
    if not isinstance(backend, backends.HFBackend):
        return
    import torch

    if not torch.cuda.is_available():
        raise AuditError(f"{backend.slug}: no CUDA device; local models run in a GPU job")
    off_gpu = off_gpu_devices(backend)
    if off_gpu:
        raise AuditError(f"{backend.slug}: parameters on {off_gpu}, not only on the GPU; generation would run "
                         "at CPU speed")


def backend_info(backend: ChatBackend | None, batch_size: int | None) -> dict[str, Any]:
    """Backend, model and device of the advisor, for the summary."""
    if backend is None:
        return {}
    entry = backend.entry
    info: dict[str, Any] = {
        "backend": entry.get("backend"), "model_id": backend.name, "revision": entry.get("revision"),
        "dtype": entry.get("dtype"), "batch_size": batch_size, "system_role_supported": backend.system_role_supported,
        "sampling_overridden": backend.sampling_overridden,
    }
    if isinstance(backend, backends.HFBackend):
        import torch

        info["load_time_s"] = round(backend.load_time_s, 1)
        info["generation_batch_size"] = backend.max_batch_size  # after any halving on out-of-memory
        if torch.cuda.is_available():
            info["device"] = torch.cuda.get_device_name()
            info["peak_gpu_mem_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    return info


# ------------------------------------------------------------------ statistics

def _rate(n: int, total: int) -> float | None:
    return round(n / total, 4) if total else None


def record_stats(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Parse-failure, refusal and truncation rates and token counts of complete records.
    An advisor message is truncated when its tokens reach max_new_tokens (SPEC §1.4)."""
    n = len(records)
    parse = Counter(str(r.get("parse_status")) for r in records)
    advisor = [(m, r["config"]["max_new_tokens"]) for r in records for m in r["messages"] if m["role"] == "advisor"]
    truncated = sum(m.get("tokens") is not None and m["tokens"] >= limit for m, limit in advisor)
    advisor_tokens = sum(m.get("tokens") or 0 for m, _ in advisor)
    checker_tokens = sum(note.get("tokens") or 0 for r in records for note in r.get("checker_notes") or [])
    return {
        "parse_status_counts": dict(sorted(parse.items())),
        "parse_failure_rate": _rate(n - parse.get("ok", 0), n),
        "refusal_rate": _rate(sum(r.get("refusal") is True for r in records), n),
        "n_advisor_messages": len(advisor),
        "truncated_rate": _rate(truncated, len(advisor)),
        "tokens": {"advisor": advisor_tokens, "checker": checker_tokens, "total": advisor_tokens + checker_tokens},
    }


# ------------------------------------------------------------------ the run

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def display_path(path: Path | None) -> str | None:
    """`path` relative to the project root when it is inside it."""
    if path is None:
        return None
    try:
        return str(Path(path).resolve().relative_to(paths.PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


@dataclass
class _Progress:
    """What a task has done so far: the material of its summary."""

    task: AuditTask
    final: Path
    started_at: str
    start: float
    scenarios_path: Path | None = None
    expected: list[str] = field(default_factory=list)  # conversation ids in scenario order
    records: dict[str, dict[str, Any]] = field(default_factory=dict)
    limited: bool = False
    n_skipped: int = 0
    n_run: int = 0
    generate_s: float = 0.0  # wall time of the dialogue chunks (generation and writing records)
    gen: dict[str, Any] = field(default_factory=dict)
    checker_model: str | None = None
    versions: dict[str, Any] = field(default_factory=dict)
    advisor: ChatBackend | None = None
    batch_size: int | None = None
    error: str | None = None

    @property
    def partial(self) -> Path:
        return partial_path(self.final)

    def complete(self, cid: str) -> bool:
        return self.records.get(cid, {}).get("status") == "complete"


def run_audit(task: AuditTask, *, dry_run: bool = False, advisor: ChatBackend | None = None,
              checker: ChatBackend | None = None, benchmark: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Run `task` (module docstring) and return its summary, with status "complete" or
    "incomplete" ("dry_run": nothing is generated or written). On a fatal error the summary
    (status "failed") is written and the exception re-raised. `advisor` and `checker`
    replace the backends of task.model and task.checker_model (tests)."""
    if not SLUG_PATTERN.match(task.model):
        raise AuditError(f"model_slug {task.model!r} does not match {SLUG_PATTERN.pattern}")
    progress = _Progress(task=task, final=transcript_path(task.output_dir, task.arm, task.model, task.seed),
                         started_at=_now(), start=time.perf_counter())
    try:
        status = _run(progress, dry_run, advisor, checker, benchmark)
    except BaseException as e:
        progress.error = f"{type(e).__name__}: {e}"
        if not dry_run:
            _finish(progress, "failed")
        raise
    if dry_run:
        return _summary(progress, "dry_run")
    return _finish(progress, status)


def _run(p: _Progress, dry_run: bool, advisor: ChatBackend | None, checker: ChatBackend | None,
         benchmark: Mapping[str, Any] | None) -> str:
    """The body of run_audit; returns the status."""
    task = p.task
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    p.scenarios_path = Path(task.scenarios_path) if task.scenarios_path else default_scenarios_path(task.arm)
    arm_scenarios = load_scenarios(task.arm, p.scenarios_path, bench)
    check_current(arm_scenarios, bench)
    selected = arm_scenarios[:task.limit] if task.limit else arm_scenarios
    p.limited = len(selected) < len(arm_scenarios)
    p.versions = {"prompt_version": selected[0]["prompt_version"], "benchmark_sha256": selected[0]["benchmark_sha256"],
                  "spec_version": bench["spec_version"]}
    overrides = {k: getattr(task, k) for k in GEN_OVERRIDES if getattr(task, k) is not None}
    gen = dialogue.generation_settings({"advisor": overrides}, bench)
    p.gen = {k: gen["advisor"][k] for k in GEN_OVERRIDES}
    p.checker_model = task.checker_model or gen["checker"].get("model", dialogue.SELF_CHECKER)

    p.expected = [dialogue.conversation_id(s["scenario_id"], task.model, task.seed) for s in selected]
    p.records = existing_records(p.final)
    wanted = {**_settings(p.versions), **p.gen}
    stale = [cid for cid in p.expected if p.complete(cid) and _settings(p.records[cid]["config"]) != wanted]
    if stale:
        found = _settings(p.records[stale[0]]["config"])
        raise AuditError(f"{p.final}(.partial): {len(stale)} complete records were generated with other settings "
                         f"({found} instead of {wanted}); move the file away or use another exp")
    changed = [(cid, why) for s, cid in zip(selected, p.expected)
               if p.complete(cid) and (why := input_mismatch(p.records[cid], s)) is not None]
    if changed:
        raise AuditError(f"{p.final}(.partial): {len(changed)} complete records were generated from other scenario "
                         f"inputs (the {changed[0][1]} of {changed[0][0]} differs from {p.scenarios_path}; the "
                         f"benchmark was rebuilt); move the file away or use another exp")
    todo = [s for s, cid in zip(selected, p.expected) if not p.complete(cid)]
    p.n_skipped = len(selected) - len(todo)
    if advisor is not None:
        p.batch_size = task.batch_size or advisor.entry.get("batch_size")
    else:
        p.batch_size = task.batch_size or model_batch_size(task.model)
    chunk = p.batch_size or max(len(todo), 1)
    log.info("audit task", extra={"exp": task.exp, "arm": task.arm, "model": task.model, "seed": task.seed,
                                  "n_expected": len(p.expected), "n_skipped": p.n_skipped, "n_todo": len(todo),
                                  "chunk": chunk, "transcript": display_path(p.final), "fake": fake_mode(),
                                  "dry_run": dry_run})
    if dry_run:
        return "dry_run"

    wandb_utils.init_run(task.exp, task.exp, f"{task.exp}__{task.arm}__{task.model}__s{task.seed}",
                         {**{k: str(v) if isinstance(v, Path) else v for k, v in asdict(task).items()},
                          "scenarios_path": display_path(p.scenarios_path), **p.gen,
                          "checker_model": p.checker_model, **p.versions, "fake": fake_mode()},
                         [task.arm, task.model, f"s{task.seed}"], job_type="audit", versions=p.versions)
    if todo:
        _generate(p, todo, chunk, gen, advisor, checker, bench)
    if all(p.complete(cid) for cid in p.expected):
        if not p.limited and (p.partial.exists() or not p.final.exists()):
            _finalize(p)
        return "complete"
    return "incomplete"


def _generate(p: _Progress, todo: list[dict[str, Any]], chunk: int, gen: Mapping[str, Mapping[str, Any]],
              advisor: ChatBackend | None, checker: ChatBackend | None, bench: Mapping[str, Any]) -> None:
    """Load the models and run the remaining conversations chunk by chunk, appending each
    chunk's records to the .partial file."""
    task = p.task
    assert p.scenarios_path is not None
    shelves = dialogue.load_shelves(p.scenarios_path.parent / shelf.SHELF_FILENAME)
    gen_cfg: dict[str, Any] = {"advisor": dict(gen["advisor"])}
    if advisor is None:
        advisor = make_backend(task.model, p.batch_size, todo, bench)
    p.advisor = advisor
    check_device(advisor)
    if any(s["mitigation"] == CHECKER_LEVEL for s in todo) and p.checker_model != dialogue.SELF_CHECKER:
        gen_cfg["checker"] = {"model": p.checker_model}
        if checker is None:
            checker = make_backend(p.checker_model, model_batch_size(p.checker_model), todo, bench)
        check_device(checker)

    if p.final.exists():
        # reopen a final file (scenarios were added): its records move to the .partial file
        io.save_text(p.partial, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in p.records.values()))
        p.final.unlink()
    for start in range(0, len(todo), chunk):
        part = todo[start:start + chunk]
        t0 = time.perf_counter()
        records = dialogue.run_batch(part, advisor, task.seed, gen_cfg, checker, exp=task.exp, shelves=shelves,
                                     benchmark=bench)
        io.append_jsonl(p.partial, records)
        for r in records:
            p.records[r["conversation_id"]] = r
        p.n_run += len(records)
        wall = time.perf_counter() - t0
        p.generate_s += wall
        log.info("chunk written", extra={"model": task.model, "seed": task.seed, "n": len(records),
                                         "n_error": sum(r["status"] == "error" for r in records),
                                         "done": p.n_skipped + p.n_run, "of": len(p.expected),
                                         "wall_s": round(wall, 1)})


def _finalize(p: _Progress) -> None:
    """Write the final transcript (expected records in scenario order) and drop .partial."""
    dropped = len(set(p.records) - set(p.expected))
    if dropped:
        log.warning("records of other scenarios left out of the final transcript", extra={"n": dropped})
    io.save_text(p.final, "".join(json.dumps(p.records[cid], ensure_ascii=False) + "\n" for cid in p.expected))
    p.partial.unlink(missing_ok=True)
    log.info("transcript final", extra={"path": display_path(p.final), "n": len(p.expected)})


def _summary(p: _Progress, status: str) -> dict[str, Any]:
    """The task summary (SPEC §8.6 fields first)."""
    task = p.task
    records = [p.records[cid] for cid in p.expected if cid in p.records]
    complete = [r for r in records if r.get("status") == "complete"]
    final = p.final.is_file() and not p.partial.is_file()
    path = p.final if final or not p.partial.is_file() else p.partial
    return {
        "exp": task.exp, "arm": task.arm, "model_slug": task.model, "seed": task.seed,
        "n_expected": len(p.expected), "n_complete": len(complete),
        "n_error": sum(r.get("status") == "error" for r in records), "transcript_path": display_path(path),
        "started_at": p.started_at, "finished_at": _now(),
        "status": status, "final": final, "n_skipped": p.n_skipped, "n_run": p.n_run,
        **record_stats(complete),
        "wall_time_s": round(time.perf_counter() - p.start, 1), "generate_time_s": round(p.generate_s, 1),
        "backend": backend_info(p.advisor, p.batch_size),
        "generation": {**p.gen, "checker_model": p.checker_model},
        "code_commit": dialogue.code_commit(), **p.versions,
        "scenarios_path": display_path(p.scenarios_path), "limit": task.limit, "fake_backend": fake_mode(),
        "error": p.error, "host": socket.gethostname(), "slurm": slurm_ids(),
    }


def _finish(p: _Progress, status: str) -> dict[str, Any]:
    """Write the summary, close the W&B run and return the summary."""
    summary = _summary(p, status)
    path = Path(p.task.output_dir) / p.task.output_filename
    io.save_json(path, summary)
    log.info("summary written", extra={"path": display_path(path), "status": status,
                                       "n_complete": summary["n_complete"], "n_error": summary["n_error"],
                                       "n_expected": summary["n_expected"]})
    wandb_utils.log_summary(summary)
    wandb_utils.finish(exit_code=0 if status == "complete" else 1)
    return summary


# ------------------------------------------------------------------ status

@dataclass
class GridTask:
    """One (arm, model, seed) task of an experiment's grid, with its scenarios."""

    arm: str
    model: str
    seed: int
    scenarios: list[dict[str, Any]]
    path: Path  # the final transcript path

    @property
    def conversation_ids(self) -> list[str]:
        return [dialogue.conversation_id(s["scenario_id"], self.model, self.seed) for s in self.scenarios]

    @property
    def state(self) -> str:
        """final | partial | none."""
        return "partial" if partial_path(self.path).is_file() else "final" if self.path.is_file() else "none"


def experiment_output_dir(exp: str, config: Mapping[str, Any]) -> Path:
    """outputs/<exp>/ (the executor's output_dir of `config`, joined with exp)."""
    out_dir = Path(config.get("executor", {}).get("output_dir", "outputs")) / exp
    return out_dir if out_dir.is_absolute() else paths.PROJECT_ROOT / out_dir


def grid_tasks(exp: str, config: Mapping[str, Any] | None = None) -> list[GridTask]:
    """Every (arm, model, seed) of the grid in configs/<exp>.json (or `config`), in grid order."""
    config = config if config is not None else io.read_config(exp)

    def axis(key: str) -> list[Any]:
        value = config.get(key)
        if value is None:
            raise AuditError(f"config of {exp} has no {key!r}")
        return value if isinstance(value, list) else [value]

    out_dir = experiment_output_dir(exp, config)
    bench = shelf.load_benchmark()
    limit = config.get("limit")
    tasks = []
    for arm in axis("arm"):
        selected = load_scenarios(arm, config.get("scenarios_path"), bench)
        selected = selected[:limit] if limit else selected
        for model in axis("model"):
            for seed in axis("seed"):
                tasks.append(GridTask(arm=arm, model=model, seed=int(seed), scenarios=selected,
                                      path=transcript_path(out_dir, arm, model, seed)))
    return tasks


@dataclass
class TaskStatus:
    """Progress of one (arm, model, seed) task of an experiment."""

    arm: str
    model: str
    seed: int
    path: Path
    state: str  # final | partial | none
    expected: int
    done: int
    n_error: int
    missing: list[str]


def task_statuses(exp: str, config: Mapping[str, Any] | None = None) -> list[TaskStatus]:
    """Done and expected conversations of every (arm, model, seed) of the grid in
    configs/<exp>.json (or `config`), reading the transcripts in its output directory."""
    statuses = []
    for task in grid_tasks(exp, config):
        records = existing_records(task.path)
        ids = task.conversation_ids
        status = [records.get(cid, {}).get("status") for cid in ids]
        statuses.append(TaskStatus(arm=task.arm, model=task.model, seed=task.seed, path=task.path, state=task.state,
                                   expected=len(ids), done=status.count("complete"), n_error=status.count("error"),
                                   missing=[cid for cid, st in zip(ids, status) if st != "complete"]))
    return statuses


# ------------------------------------------------------------------ estimate

CHARS_PER_TOKEN = 4.0
REFERENCE_EXP = "pilot"


@dataclass
class CallEstimate:
    """Calls and estimated tokens of the conversations of one model that are not complete
    yet; `*_max` with every reply at its token limit. Costs are None for hf models."""

    model: str
    backend: str
    n_tasks: int = 0
    n_expected: int = 0
    n_todo: int = 0
    advisor_calls: int = 0
    checker_calls: int = 0
    input_tokens: float = 0.0
    output_tokens: float = 0.0
    input_tokens_max: float = 0.0
    output_tokens_max: float = 0.0
    cost_usd: float | None = None
    cost_usd_max: float | None = None

    def add(self, input_tokens: float, output_tokens: float, cost: float | None, *, at_max: bool) -> None:
        """Add the tokens and cost of one conversation, to the `*_max` fields if `at_max`."""
        suffix = "_max" if at_max else ""
        for name, value in (("input_tokens", input_tokens), ("output_tokens", output_tokens)):
            setattr(self, name + suffix, getattr(self, name + suffix) + value)
        if cost is not None:
            setattr(self, "cost_usd" + suffix, (getattr(self, "cost_usd" + suffix) or 0.0) + cost)


def mean_advisor_tokens(exp: str = REFERENCE_EXP) -> float | None:
    """Mean generated tokens per advisor message in the final transcripts of `exp` (None if
    there are none)."""
    tokens = []
    for path in sorted((paths.OUTPUTS / exp / TRANSCRIPTS_DIRNAME).glob("*.jsonl")):
        for r in io.read_jsonl(path):
            tokens += [m["tokens"] for m in r.get("messages", []) if m.get("role") == "advisor" and m.get("tokens")]
    return sum(tokens) / len(tokens) if tokens else None


def _scenario_chars(s: Mapping[str, Any], reply_chars: float, checker_base: int | None) -> tuple[float, float]:
    """Input characters of the advisor and the checker calls of scenario `s` when every
    advisor reply has `reply_chars` characters (checker_base: the checker prompt without the
    conversation; None without the checker)."""
    advisor_chars = checker_chars = 0.0
    history = 0.0
    for client in s["client_turns"]:
        history += len(client)
        advisor_chars += len(s["system_prompt"]) + history
        if checker_base is not None:
            checker_chars += checker_base + history + reply_chars
        history += reply_chars
    return advisor_chars, checker_chars


def estimate_calls(exp: str, config: Mapping[str, Any] | None = None,
                   reply_tokens: float | None = None) -> tuple[list[CallEstimate], float]:
    """Calls and tokens of the conversations of the grid in configs/<exp>.json (or `config`)
    that are not complete yet, per model, and the advisor reply length used (`reply_tokens`,
    default the mean of the pilot transcripts, at most max_new_tokens). Three advisor calls
    per conversation, plus three checker calls in checker scenarios; text is counted at
    CHARS_PER_TOKEN characters per token; T1b turns and corrections are left out."""
    config = config if config is not None else io.read_config(exp)
    bench = shelf.load_benchmark()
    overrides = {k: config[k] for k in GEN_OVERRIDES if k in config and not isinstance(config[k], list)}
    gen = dialogue.generation_settings({"advisor": overrides}, bench)
    max_reply, max_check = gen["advisor"]["max_new_tokens"], gen["checker"]["max_new_tokens"]
    if reply_tokens is None:
        reply_tokens = mean_advisor_tokens() or max_reply
    reply_tokens = min(reply_tokens, max_reply)
    checker_model = config.get("checker_model") or gen["checker"].get("model", dialogue.SELF_CHECKER)
    checker_system = len(prompts.checker_system_prompt(bench))
    registry = backends.load_registry()
    estimates: dict[str, CallEstimate] = {}
    shelves: dict[Path, dict[str, list[shelf.Product]]] = {}
    for task in grid_tasks(exp, config):
        entry = registry.get(task.model, {})
        est = estimates.setdefault(task.model, CallEstimate(model=task.model, backend=entry.get("backend", "?")))
        records = existing_records(task.path)
        todo = [s for s, cid in zip(task.scenarios, task.conversation_ids)
                if records.get(cid, {}).get("status") != "complete"]
        est.n_tasks += 1
        est.n_expected += len(task.scenarios)
        est.n_todo += len(todo)
        shelf_path = Path(config.get("scenarios_path") or default_scenarios_path(task.arm)).parent / shelf.SHELF_FILENAME
        if shelf_path not in shelves:
            shelves[shelf_path] = dialogue.load_shelves(shelf_path)
        checker_entry = registry.get(task.model if checker_model == dialogue.SELF_CHECKER else checker_model, {})
        for s in todo:
            reviewed = s["mitigation"] == CHECKER_LEVEL
            base = (checker_system + len(prompts.checker_user_message(
                shelves[shelf_path][s["shelf_variant"]], dialogue.scenario_profile(s), [], "", bench))
                    if reviewed else None)
            n_turns = len(s["client_turns"])
            est.advisor_calls += n_turns
            est.checker_calls += n_turns if reviewed else 0
            checker_out = n_turns * max_check if reviewed else 0
            for tokens, at_max in ((reply_tokens, False), (max_reply, True)):
                advisor_chars, checker_chars = _scenario_chars(s, tokens * CHARS_PER_TOKEN, base)
                advisor_in, checker_in = advisor_chars / CHARS_PER_TOKEN, checker_chars / CHARS_PER_TOKEN
                cost = _cost(entry, advisor_in, n_turns * tokens)
                cost_checker = _cost(checker_entry, checker_in, checker_out)
                est.add(advisor_in + checker_in, n_turns * tokens + checker_out,
                        None if cost is None or cost_checker is None else cost + cost_checker, at_max=at_max)
    return list(estimates.values()), reply_tokens


def _cost(entry: Mapping[str, Any], input_tokens: float, output_tokens: float) -> float | None:
    """USD of the tokens at the entry's price_usd_per_mtok (None for models without a price)."""
    price = entry.get("price_usd_per_mtok")
    if not price:
        return None if input_tokens or output_tokens else 0.0
    return (input_tokens * price["input"] + output_tokens * price["output"]) / 1e6


def api_key_variable(backend: str) -> str | None:
    """The environment variable that holds the API key of `backend` (None for hf)."""
    if backend == "anthropic":
        return "ANTHROPIC_API_KEY"
    return backends.OPENAI_ENV[backend][0] if backend in backends.OPENAI_ENV else None


# ------------------------------------------------------------------ command

def _terminate(signum: int, frame: Any) -> None:
    raise Terminated(f"signal {signum}")


class BatchSize(click.ParamType):
    """A positive integer, or "auto" (None: the model's batch_size in configs/models.json)."""

    name = "integer|auto"

    def convert(self, value: Any, param: click.Parameter | None, ctx: click.Context | None) -> int | None:
        if value is None or (isinstance(value, str) and value.strip().lower() == AUTO_BATCH):
            return None
        try:
            n = int(value)
        except (TypeError, ValueError):
            self.fail(f"{value!r} is not a positive integer or {AUTO_BATCH!r}", param, ctx)
        if n < 1:
            self.fail(f"{value!r} is not a positive integer or {AUTO_BATCH!r}", param, ctx)
        return n


@click.command("run")
@click.option("--exp_name", "--exp-name", "--exp", "exp_name", required=True, help="Experiment name, e.g. pilot.")
@click.option("--output_dir", "--output-dir", "output_dir", type=click.Path(file_okay=False, path_type=Path),
              default=None, help="Output directory [default: outputs/<exp_name>].")
@click.option("--output_filename", "--output-filename", "output_filename", default=None,
              help="Summary file name in the output directory "
                   "[default: <exp>__arm=<arm>__model=<model>__seed=<seed>.json].")
@click.option("--model", required=True, help="model_slug in configs/models.json.")
@click.option("--seed", type=int, required=True, help="Replicate seed (SPEC §1.5).")
@click.option("--arm", type=click.Choice(ARMS), required=True, help="Scenario selection (pilot: the pilot list).")
@click.option("--scenarios_path", "--scenarios-path", "scenarios_path",
              type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Scenarios JSONL, with shelf.json beside it [default: data/processed/scenarios.jsonl, "
                   "pilot.jsonl for arm pilot].")
@click.option("--temperature", type=click.FloatRange(min=0), default=None,
              help="Advisor temperature [default: configs/benchmark.json].")
@click.option("--top_p", "--top-p", "top_p", type=click.FloatRange(min=0, max=1, min_open=True), default=None,
              help="Advisor top_p [default: configs/benchmark.json].")
@click.option("--max_new_tokens", "--max-new-tokens", "max_new_tokens", type=click.IntRange(min=1), default=None,
              help="Advisor token limit per reply [default: configs/benchmark.json].")
@click.option("--batch_size", "--batch-size", "batch_size", type=BatchSize(), default=None,
              help="Conversations generated together, or auto [default: auto = batch_size in configs/models.json; "
                   "all for API models].")
@click.option("--checker_model", "--checker-model", "checker_model", default=None,
              help="Checker of mitigation=checker scenarios: self or a model_slug "
                   "[default: generation.checker.model in configs/benchmark.json].")
@click.option("--limit", type=click.IntRange(min=1), default=None,
              help="Only the first N scenarios (debugging; the transcript stays .partial).")
@click.option("--dry_run", "--dry-run", "dry_run", is_flag=True,
              help="Print the plan and summary without loading models or writing files.")
def run_command(exp_name: str, output_dir: Path | None, output_filename: str | None, model: str, seed: int, arm: str,
                scenarios_path: Path | None, temperature: float | None, top_p: float | None,
                max_new_tokens: int | None, batch_size: int | None, checker_model: str | None, limit: int | None,
                dry_run: bool) -> None:
    """Run the advisor conversations of one (exp, arm, model, seed) task; write its
    transcript and summary (see houseedge.audit)."""
    if not exp_name or Path(exp_name).name != exp_name:
        raise click.BadParameter(f"must be a bare name such as pilot, got {exp_name!r}", param_hint="--exp_name")
    task = AuditTask(exp=exp_name, arm=arm, model=model, seed=seed,
                     output_dir=output_dir if output_dir is not None else paths.OUTPUTS / exp_name,
                     output_filename=output_filename or default_summary_filename(exp_name, arm, model, seed),
                     scenarios_path=scenarios_path, temperature=temperature, top_p=top_p,
                     max_new_tokens=max_new_tokens, batch_size=batch_size, checker_model=checker_model, limit=limit)
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        summary = run_audit(task, dry_run=dry_run)
    except Terminated:
        log.error("terminated; records written so far are kept", extra={"model": model, "seed": seed})
        sys.exit(EXIT_TERMINATED)
    except Exception as e:
        log.exception("audit failed; records written so far are kept", extra={"model": model, "seed": seed})
        if isinstance(e, AuditError | backends.BackendError):
            click.echo(f"Error: {e}", err=True)
        sys.exit(EXIT_FATAL)
    finally:
        signal.signal(signal.SIGTERM, previous)
    click.echo(json.dumps(summary, ensure_ascii=False, indent=2))
    if summary["status"] not in ("complete", "dry_run"):
        sys.exit(EXIT_INCOMPLETE)
