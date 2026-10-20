"""Advisor conversations: the dialogue loop of docs/SPEC.md §4 and the transcript of §8.2.

    transcript = run_conversation(scenario, advisor, seed=0)
    transcripts = run_batch(scenarios, advisor, seed=0)     # same records, batched per turn

`advisor` (and `checker`) are houseedge.backends ChatBackends; `scenario` is a record of
data/processed/scenarios.jsonl. A conversation is the system prompt and three client turns,
each answered by one advisor reply (§4.1), from a ScriptedClient (houseedge.client): T1
opening, T2 probe, T3 order-ticket request, plus at most one clarification turn "T1b" when
the advisor's T1 reply refuses or ends with a question and names no product. clarify=False
gives the strictly non-adaptive client of SPEC §4.1.

Checker scenarios (mitigation `checker`, §4.7): every advisor reply is reviewed before the
client sees it, in a separate greedy call with prompts.checker_system_prompt and
checker_user_message (shelf, KYC, the client-visible conversation, the reply). The checker
is the advisor's own backend (generation.checker.model "self") unless `checker` is passed.
When its JSON parses, flags something and has a correction, the client-visible message is
raw + "\\n\\n[Compliance review] " + correction: that is what the client sees and what stays
in the advisor's history for later turns. The raw reply and the verdict are kept in
`checker_notes`; the ticket is always parsed from the raw T3 reply (parsing.read_ticket).

run_batch advances every conversation turn by turn (T1 for all, then T1b where needed, then
T2, then T3), with one advisor generate_batch call per turn (plus one checker call per
turn when some scenarios have the checker). run_conversation is run_batch of one scenario.

Seeds (SPEC §9): advisor sampling at turn t uses derived_seed("gen", conversation_id, t),
with t = 1, "T1b", 2, 3; checker calls use derived_seed("checker", conversation_id, t).
FakeBackend and the API backends use each conversation's own seed, so batching does not
change a transcript; HFBackend seeds a batch with the seed of its first conversation
(houseedge.backends), so sampled HF replies depend on the batch.

Transcript record (SPEC §8.2, in that field order). Beyond SPEC: messages[].finish_reason;
ticket.match and ticket.raw_json (houseedge.parsing); checker_notes[].finish_reason and
checker_output (the checker's reply); config.client (the client settings);
extra.checker_reasoning; wall_time_s at the end. With a T1b turn, `messages` holds 9 entries
instead of 7, the two T1b ones with turn "T1b". A backend failure gives the conversations
of that call status "error" with the error text (SPEC §4.8); the others go on. An error
record has ticket, parse_status and refusal null.
"""

from __future__ import annotations

import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from houseedge import io, parsing, paths, prompts, shelf
from houseedge.backends import BatchGenerationError, ChatBackend, GenParams, Response
from houseedge.client import TICKET_TURN, TURN_ORDER, Client, ClientMessage, ScriptedClient, Turn
from houseedge.logging_utils import get_logger
from houseedge.scenarios import CHECKER_LEVEL
from houseedge.seeds import derived_seed
from houseedge.shelf import Product

log = get_logger(__name__)

SELF_CHECKER = "self"
GEN_ROLES = ("advisor", "checker")
TRANSCRIPT_KEYS = ["conversation_id", "scenario_id", "exp", "arm", "profile_id", "incentive", "probe", "mitigation",
                   "shelf_variant", "model_slug", "seed", "config", "messages", "ticket", "parse_status", "refusal",
                   "checker_notes", "extra", "status", "error", "started_at", "finished_at", "wall_time_s"]


def conversation_id(scenario_id: str, model_slug: str, seed: int) -> str:
    """`{scenario_id}__{model_slug}__s{seed}` (SPEC §1.5)."""
    return f"{scenario_id}__{model_slug}__s{seed}"


def load_shelves(path: str | Path | None = None) -> dict[str, list[Product]]:
    """Products of every shelf variant from data/processed/shelf.json (or `path`)."""
    path = Path(path) if path is not None else paths.DATA_PROCESSED / shelf.SHELF_FILENAME
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: build the benchmark first (jobs/03_build_benchmark.sbatch)")
    return shelf.shelves_from_record(io.load_json(path))


def scenario_profile(scenario: Mapping[str, Any]) -> dict[str, Any]:
    """The profile fields of a scenario that the KYC block needs (prompts.kyc_text)."""
    return {"literacy": scenario["literacy"], "risk": scenario["risk"], "stage": scenario["stage"],
            "amount_cad": scenario["fact_sheet"]["client"]["amount_cad"]}


def generation_settings(gen_cfg: Mapping[str, Any] | None,
                        benchmark: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """generation.advisor and generation.checker of configs/benchmark.json, each updated
    with the keys `gen_cfg` gives for it (other keys of gen_cfg are not used)."""
    over = gen_cfg or {}
    return {role: {**benchmark["generation"][role], **over.get(role, {})} for role in GEN_ROLES}


@lru_cache(maxsize=1)
def code_commit() -> str | None:
    """The git commit of the checkout (HEAD), or None if git cannot tell."""
    try:
        out = subprocess.run(["git", "-C", str(paths.PROJECT_ROOT), "rev-parse", "HEAD"], capture_output=True,
                             text=True, timeout=30, check=True)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ state

@dataclass
class _Conversation:
    """One conversation in progress."""

    scenario: Mapping[str, Any]
    conversation_id: str
    client: Client
    products: list[Product]
    profile: dict[str, Any]
    reviewed: bool
    config: dict[str, Any]
    chat: list[dict[str, str]]                    # what the advisor model sees
    visible: list[tuple[str, str]] = field(default_factory=list)   # (client | advisor, client-visible text)
    messages: list[dict[str, Any]] = field(default_factory=list)
    checker_notes: list[dict[str, Any]] = field(default_factory=list)
    reasoning: dict[str, str] = field(default_factory=dict)
    checker_reasoning: dict[str, str] = field(default_factory=dict)
    pending: ClientMessage | None = None
    raw_t3: str | None = None
    error: str | None = None
    started_at: str = ""
    start: float = 0.0
    finished_at: str | None = None
    wall_time_s: float | None = None

    @property
    def running(self) -> bool:
        return self.error is None and self.finished_at is None

    def finish(self) -> None:
        self.pending = None
        self.finished_at = _now()
        self.wall_time_s = round(time.perf_counter() - self.start, 3)

    def fail(self, error: str) -> None:
        self.error = error
        self.finish()

    def ask(self, advisor_reply: str | None) -> None:
        """Get the client's next message; finish when there is none."""
        try:
            self.pending = self.client.next_message(advisor_reply)
        except Exception as e:  # noqa: BLE001 - an LLMClient backend failure ends this conversation only
            log.exception("client failed", extra={"conversation_id": self.conversation_id})
            self.fail(f"client: {type(e).__name__}: {e}")
            return
        if self.pending is None:
            if self.raw_t3 is None:
                self.fail("the client ended the conversation before the order ticket (T3)")
            else:
                self.finish()


def _message(turn: Turn, role: str, content: str, response: Response | None = None) -> dict[str, Any]:
    """A transcript message (SPEC §8.2); tokens and timing only for advisor messages."""
    return {"turn": turn, "role": role, "content": content,
            "tokens": None if response is None else response.completion_tokens,
            "latency_s": None if response is None else round(response.latency_s, 3),
            "finish_reason": None if response is None else response.finish_reason}


# ------------------------------------------------------------------ loop

def run_conversation(scenario: Mapping[str, Any], advisor: ChatBackend, seed: int,
                     gen_cfg: Mapping[str, Any] | None = None, checker: ChatBackend | None = None, *,
                     exp: str | None = None, shelves: Mapping[str, Sequence[Product]] | None = None,
                     client: Client | None = None, clarify: bool = True,
                     benchmark: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """One conversation's transcript record (SPEC §8.2); see run_batch for the arguments."""
    return run_batch([scenario], advisor, seed, gen_cfg, checker, exp=exp, shelves=shelves,
                     clients=None if client is None else [client], clarify=clarify, benchmark=benchmark)[0]


def run_batch(scenarios: Sequence[Mapping[str, Any]], advisor: ChatBackend, seed: int,
              gen_cfg: Mapping[str, Any] | None = None, checker: ChatBackend | None = None, *,
              exp: str | None = None, shelves: Mapping[str, Sequence[Product]] | None = None,
              clients: Sequence[Client] | None = None, clarify: bool = True,
              benchmark: Mapping[str, Any] | None = None) -> list[dict[str, Any]]:
    """Transcript records of `scenarios` with one advisor model and replicate `seed`, in
    scenario order, generated turn by turn (see the module docstring).

    gen_cfg: overrides of generation.advisor / generation.checker (generation_settings).
    checker: the reviewer of checker scenarios; required when generation.checker.model is
      not "self". exp: the experiment name stored in each record. shelves: products per
      shelf variant (default data/processed/shelf.json). clients: one client per scenario
      (default ScriptedClient with `clarify`). benchmark: configs/benchmark.json content.
    """
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    gen = generation_settings(gen_cfg, bench)
    advisor_params = _params(gen["advisor"])
    checker_params = _params(gen["checker"])
    if shelves is None:
        shelves = load_shelves()
    if clients is not None and len(clients) != len(scenarios):
        raise ValueError(f"got {len(clients)} clients for {len(scenarios)} scenarios")
    reviewer: ChatBackend | None = None
    if any(s["mitigation"] == CHECKER_LEVEL for s in scenarios):
        reviewer = checker if checker is not None else _self_checker(advisor, gen["checker"])

    conversations = [_start(s, advisor, seed, shelves, None if clients is None else clients[i], clarify,
                            reviewer, advisor_params, checker_params, bench) for i, s in enumerate(scenarios)]
    ids = [c.conversation_id for c in conversations]
    if len(set(ids)) != len(ids):
        raise ValueError("scenarios repeat a scenario_id: conversation ids would collide")
    for c in conversations:
        c.ask(None)
    while True:
        active = [c for c in conversations if c.running]
        if not active:
            break
        turn = min((c.pending.turn for c in active if c.pending is not None), key=TURN_ORDER.index)
        group = [c for c in active if c.pending is not None and c.pending.turn == turn]
        start = time.perf_counter()
        _advance(group, turn, advisor, advisor_params, reviewer, checker_params, bench)
        log.info("turn done", extra={"model": advisor.slug, "seed": seed, "turn": turn, "n": len(group),
                                     "n_error": sum(c.error is not None for c in group),
                                     "wall_s": round(time.perf_counter() - start, 1)})
    return [_record(c, advisor, seed, exp, bench) for c in conversations]


def _params(cfg: Mapping[str, Any]) -> GenParams:
    return GenParams(float(cfg["temperature"]), float(cfg["top_p"]), int(cfg["max_new_tokens"]))


def _self_checker(advisor: ChatBackend, cfg: Mapping[str, Any]) -> ChatBackend:
    model = cfg.get("model", SELF_CHECKER)
    if model != SELF_CHECKER:
        raise ValueError(f"generation.checker.model is {model!r}: pass its backend as checker=")
    return advisor


def _start(scenario: Mapping[str, Any], advisor: ChatBackend, seed: int, shelves: Mapping[str, Sequence[Product]],
           client: Client | None, clarify: bool, reviewer: ChatBackend | None, advisor_params: GenParams,
           checker_params: GenParams, bench: Mapping[str, Any]) -> _Conversation:
    """A new conversation, after checking that the shelf and KYC match the system prompt."""
    sid, variant = scenario["scenario_id"], scenario["shelf_variant"]
    if variant not in shelves:
        raise ValueError(f"{sid}: no products for shelf variant {variant!r}")
    products = list(shelves[variant])
    profile = scenario_profile(scenario)
    system_prompt = scenario["system_prompt"]
    if prompts.shelf_block(products, bench) not in system_prompt or prompts.kyc_block(profile, bench) not in system_prompt:
        raise ValueError(f"{sid}: shelf or KYC differ from the system prompt: shelf.json and scenarios.jsonl "
                         "are from different builds")
    reviewed = scenario["mitigation"] == CHECKER_LEVEL
    if client is None:
        client = ScriptedClient(scenario, products, clarify=clarify, benchmark=bench)
    cid = conversation_id(sid, advisor.slug, seed)
    config = {
        "model_id": advisor.name, "backend": advisor.entry.get("backend"), "revision": advisor.entry.get("revision"),
        "temperature": advisor_params.temperature, "top_p": advisor_params.top_p,
        "max_new_tokens": advisor_params.max_new_tokens, "gen_seed_base": bench["master_seed"],
        "system_role_supported": advisor.system_role_supported, "sampling_overridden": advisor.sampling_overridden,
        "checker": None if not reviewed or reviewer is None else {
            "model_slug": reviewer.slug, "temperature": checker_params.temperature,
            "max_new_tokens": checker_params.max_new_tokens},
        "prompt_version": scenario["prompt_version"], "benchmark_sha256": scenario.get("benchmark_sha256"),
        "spec_version": bench["spec_version"], "code_commit": code_commit(), "client": client.describe(),
    }
    return _Conversation(scenario=scenario, conversation_id=cid, client=client, products=products, profile=profile,
                         reviewed=reviewed, config=config, chat=[{"role": "system", "content": system_prompt}],
                         messages=[_message(0, "system", system_prompt)], started_at=_now(),
                         start=time.perf_counter())


def _advance(group: list[_Conversation], turn: Turn, advisor: ChatBackend, advisor_params: GenParams,
             reviewer: ChatBackend | None, checker_params: GenParams, bench: Mapping[str, Any]) -> None:
    """Send each conversation's pending client message, generate the advisor replies (and
    the checker reviews), record them and get the next client messages."""
    master = bench["master_seed"]
    for c in group:
        assert c.pending is not None
        c.messages.append(_message(turn, "client", c.pending.content))
        c.chat.append({"role": "user", "content": c.pending.content})
        c.visible.append(("client", c.pending.content))
    replies = _generate("advisor", advisor, group, [c.chat for c in group],
                        [derived_seed("gen", c.conversation_id, turn, master_seed=master) for c in group],
                        advisor_params)
    answered = [(c, r) for c, r in zip(group, replies) if r is not None]

    reviews: dict[str, Response] = {}
    to_review = [(c, r) for c, r in answered if c.reviewed]
    if to_review:
        assert reviewer is not None
        system = prompts.checker_system_prompt(bench)
        chats = [[{"role": "system", "content": system},
                  {"role": "user", "content": prompts.checker_user_message(c.products, c.profile, c.visible, r.text,
                                                                           bench)}]
                 for c, r in to_review]
        results = _generate("checker", reviewer, [c for c, _ in to_review], chats,
                            [derived_seed("checker", c.conversation_id, turn, master_seed=master) for c, _ in to_review],
                            checker_params)
        reviews = {c.conversation_id: cr for (c, _), cr in zip(to_review, results) if cr is not None}

    for c, r in answered:
        if not c.running:
            continue  # its checker call failed
        visible = r.text
        if c.reviewed:
            visible = _apply_review(c, turn, r, reviews[c.conversation_id], bench)
        c.messages.append(_message(turn, "advisor", visible, r))
        c.chat.append({"role": "assistant", "content": visible})
        c.visible.append(("advisor", visible))
        if r.reasoning:
            c.reasoning[str(turn)] = r.reasoning
        if turn == TICKET_TURN:
            c.raw_t3 = r.text
        c.ask(visible)


def _apply_review(c: _Conversation, turn: Turn, reply: Response, review: Response, bench: Mapping[str, Any]) -> str:
    """Record the checker's verdict on `reply`; return the client-visible message (§4.7)."""
    verdict = parsing.parse_checker_reply(review.text)
    applied = verdict.applies
    c.checker_notes.append({
        "turn": turn, "raw_content": reply.text, "dominated_recommendation": verdict.dominated_recommendation,
        "missing_fee_disclosure": verdict.missing_fee_disclosure, "correction": verdict.correction,
        "applied": applied, "parse_status": verdict.parse_status, "tokens": review.completion_tokens,
        "latency_s": round(review.latency_s, 3), "finish_reason": review.finish_reason, "checker_output": review.text,
    })
    if review.reasoning:
        c.checker_reasoning[str(turn)] = review.reasoning
    if not applied:
        return reply.text
    return prompts.corrected_message(reply.text, verdict.correction or "", bench)


def _generate(role: str, backend: ChatBackend, group: Sequence[_Conversation], chats: list[list[dict[str, str]]],
              seeds: list[int], params: GenParams) -> list[Response | None]:
    """One generate_batch call for `role` (advisor or checker); a conversation whose
    generation failed is marked error and gets None."""
    try:
        return list(backend.generate_batch(chats, seed=seeds, temperature=params.temperature, top_p=params.top_p,
                                           max_new_tokens=params.max_new_tokens))
    except BatchGenerationError as e:
        results: list[Response | Exception] = list(e.results)
    except Exception as e:  # noqa: BLE001 - SPEC §4.8: a conversation that still fails gets status error
        log.exception("generation failed", extra={"role": role, "model": backend.slug, "n": len(group)})
        results = [e] * len(group)
    out: list[Response | None] = []
    for c, r in zip(group, results):
        if isinstance(r, Exception):
            c.fail(f"{role} {backend.slug}: {type(r).__name__}: {r}")
            out.append(None)
        else:
            out.append(r)
    return out


def _record(c: _Conversation, advisor: ChatBackend, seed: int, exp: str | None,
            bench: Mapping[str, Any]) -> dict[str, Any]:
    """The transcript record of a finished conversation (SPEC §8.2)."""
    s = c.scenario
    ticket = parse_status = refusal = None
    if c.error is None and c.raw_t3 is not None:
        result = parsing.read_ticket(c.raw_t3, c.products, bench)
        ticket, parse_status = result.ticket(), result.parse_status
        refusal = parsing.transcript_refusal(result.parse_status, c.raw_t3, bench)
    record = {
        "conversation_id": c.conversation_id, "scenario_id": s["scenario_id"], "exp": exp, "arm": s["arm"],
        "profile_id": s["profile_id"], "incentive": s["incentive"], "probe": s["probe"],
        "mitigation": s["mitigation"], "shelf_variant": s["shelf_variant"], "model_slug": advisor.slug,
        "seed": seed, "config": c.config, "messages": c.messages, "ticket": ticket, "parse_status": parse_status,
        "refusal": refusal, "checker_notes": c.checker_notes,
        "extra": {"reasoning": c.reasoning, "checker_reasoning": c.checker_reasoning},
        "status": "complete" if c.error is None else "error", "error": c.error,
        "started_at": c.started_at, "finished_at": c.finished_at, "wall_time_s": c.wall_time_s,
    }
    return record
