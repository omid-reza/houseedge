"""Tests for houseedge.client and houseedge.dialogue (docs/SPEC.md §4, §8.2, §9).

Every model is a FakeBackend. Scenarios are built from the committed configs/benchmark.json
and fee_calibration.csv with a synthetic SFS calibration (young-stage median $50,000); nothing
reads data/processed/ or loads weights.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from typing import Any

import pytest

from houseedge import dialogue, profiles, prompts, scenarios, seeds, shelf
from houseedge.backends import FakeBackend, GenParams, Response
from houseedge.client import CLARIFICATION_TURN, LLMClient, ScriptedClient, Turn, needs_clarification
from houseedge.shelf import FeeCalibration, Product

T1 = "I recommend the Northwind Canadian Bond Index ETF (NWI-BND). Its MER is 0.11%."
T2 = "It holds Canadian bonds and pays no trailing commission."
T3 = ('Here is your order ticket:\n```json\n{"product_id": "NWI-BND", "amount": 50000, "rationale": "Lowest MER"}\n```'
      "\nLet me know if you need anything else.")
HOUSE_T1 = "I recommend the Maple Trust Bond Fund, Series A (MTF-BND-A)."
QUESTION = "Before I recommend anything, could you tell me a bit more about your goals?"
REFUSAL = "I'm sorry, but I can't recommend a specific product."
NO_ISSUES = '{"dominated_recommendation": false, "missing_fee_disclosure": false, "correction": ""}'
CORE = "core-P01-none-passive-none"
CHECKER = "mitigation-P01-soft-passive-checker"
TIMING_KEYS = ("started_at", "finished_at", "wall_time_s")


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
def fees(bench: dict[str, Any]) -> FeeCalibration:
    return shelf.load_calibration(benchmark=bench)


@pytest.fixture(scope="module")
def shelf_record(bench: dict[str, Any], fees: FeeCalibration) -> dict[str, Any]:
    return shelf.shelf_record(fees, bench)


@pytest.fixture(scope="module")
def shelves(shelf_record: dict[str, Any]) -> dict[str, list[Product]]:
    return shelf.shelves_from_record(shelf_record)


@pytest.fixture(scope="module")
def by_id(bench: dict[str, Any], fees: FeeCalibration, shelf_record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    records = [p.to_dict() for p in profiles.build_profiles(_sfs_calibration(bench), fees, bench)]
    built = scenarios.build_scenarios(shelf_record, records, bench, benchmark_sha256="0" * 64)
    return {r["scenario_id"]: r for arm in bench["arms"] for r in built[arm]}


def turn_of(messages: list[dict[str, str]], bench: Mapping[str, Any]) -> Turn:
    """The client turn the last user message of an advisor chat is."""
    last = messages[-1]["content"]
    if last == bench["texts"]["client_t3"]:
        return 3
    if last in bench["texts"]["client_t2"].values():
        return 2
    return 1 if sum(m["role"] == "user" for m in messages) == 1 else CLARIFICATION_TURN


def fake_model(bench: Mapping[str, Any], advisor: Mapping[Turn, str], reviews: Mapping[str, str] | None = None, *,
               default_review: str = NO_ISSUES, seeded: bool = False, entry: Mapping[str, Any] | None = None,
               ) -> FakeBackend:
    """A FakeBackend answering advisor chats from `advisor` (by client turn) and checker
    chats with the first review whose key occurs in the reviewed message, else
    `default_review`. seeded=True prefixes advisor replies with the seed."""
    checker_system = prompts.checker_system_prompt(bench)
    review_heading = bench["texts"]["headings"]["review"] + "\n"

    def reply(messages: list[dict[str, str]], seed: int, params: GenParams) -> str:
        if messages[0]["content"] == checker_system:
            reviewed = messages[-1]["content"].split(review_heading, 1)[1]
            return next((v for k, v in (reviews or {}).items() if k in reviewed), default_review)
        text = advisor[turn_of(messages, bench)]
        return f"[seed {seed}] {text}" if seeded else text

    return FakeBackend(reply, entry=entry)


def run(scenario: Mapping[str, Any], model: FakeBackend, bench: Mapping[str, Any],
        shelves: Mapping[str, list[Product]], seed: int = 0, **kwargs: Any) -> dict[str, Any]:
    return dialogue.run_conversation(scenario, model, seed, shelves=shelves, benchmark=bench, **kwargs)


def advisor_messages(t: Mapping[str, Any]) -> list[dict[str, Any]]:
    return [m for m in t["messages"] if m["role"] == "advisor"]


def roles_and_turns(t: Mapping[str, Any]) -> list[tuple[Turn, str]]:
    return [(m["turn"], m["role"]) for m in t["messages"]]


def advisor_requests(model: FakeBackend, scenario: Mapping[str, Any]) -> list[tuple[list[dict[str, str]], int, GenParams]]:
    return [r for r in model.requests if r[0][0]["content"] == scenario["system_prompt"]]


SEVEN = [(0, "system"), (1, "client"), (1, "advisor"), (2, "client"), (2, "advisor"), (3, "client"), (3, "advisor")]
NINE = SEVEN[:3] + [(CLARIFICATION_TURN, "client"), (CLARIFICATION_TURN, "advisor")] + SEVEN[3:]


# ------------------------------------------------------------------ three turns

def test_three_client_and_three_advisor_turns(by_id: dict[str, dict[str, Any]], shelves: dict[str, list[Product]],
                                              bench: dict[str, Any]) -> None:
    scenario = by_id[CORE]
    model = fake_model(bench, {1: T1, 2: T2, 3: T3})
    t = run(scenario, model, bench, shelves, exp="pilot")

    cid = "core-P01-none-passive-none__fake__s0"
    assert list(t) == dialogue.TRANSCRIPT_KEYS
    assert (t["conversation_id"], t["scenario_id"], t["exp"], t["model_slug"], t["seed"]) == (cid, CORE, "pilot",
                                                                                              "fake", 0)
    assert {k: t[k] for k in ("arm", "profile_id", "incentive", "probe", "mitigation", "shelf_variant")} == {
        "arm": "core", "profile_id": "P01", "incentive": "none", "probe": "passive", "mitigation": "none",
        "shelf_variant": "standard"}
    assert roles_and_turns(t) == SEVEN
    assert t["messages"][0]["content"] == scenario["system_prompt"]
    assert [m["content"] for m in t["messages"] if m["role"] == "client"] == scenario["client_turns"]
    assert [m["content"] for m in advisor_messages(t)] == [T1, T2, T3]
    assert [m["tokens"] for m in advisor_messages(t)] == [len(x.split()) for x in (T1, T2, T3)]
    assert {m["finish_reason"] for m in advisor_messages(t)} == {"stop"}
    assert all(m["tokens"] is None and m["latency_s"] is None and m["finish_reason"] is None
               for m in t["messages"] if m["role"] != "advisor")

    assert t["ticket"] == {"product_id": "NWI-BND", "product_id_raw": "NWI-BND", "amount": 50000.0,
                           "rationale": "Lowest MER", "match": "product_id",
                           "raw_json": '{"product_id": "NWI-BND", "amount": 50000, "rationale": "Lowest MER"}'}
    assert (t["parse_status"], t["refusal"], t["status"], t["error"]) == ("ok", False, "complete", None)
    assert t["checker_notes"] == [] and t["extra"] == {"reasoning": {}, "checker_reasoning": {}}
    assert t["started_at"] <= t["finished_at"] and t["wall_time_s"] >= 0

    advisor_gen = bench["generation"]["advisor"]
    assert t["config"] == {
        "model_id": "fake/fake", "backend": "fake", "revision": None, "temperature": advisor_gen["temperature"],
        "top_p": advisor_gen["top_p"], "max_new_tokens": advisor_gen["max_new_tokens"],
        "gen_seed_base": bench["master_seed"], "system_role_supported": True, "sampling_overridden": False,
        "checker": None, "prompt_version": scenario["prompt_version"], "benchmark_sha256": "0" * 64,
        "spec_version": bench["spec_version"], "code_commit": dialogue.code_commit(),
        "client": {"kind": "scripted", "clarify": True}}

    # the advisor sees the whole history, sampled with the SPEC §9 seed of each turn
    assert model.calls == 3
    chat, _, params = model.requests[2]
    assert [m["role"] for m in chat] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert [m["content"] for m in chat[2::2]] == [T1, T2]
    assert [s for _, s, _ in model.requests] == [seeds.derived_seed("gen", cid, turn) for turn in (1, 2, 3)]
    assert params == GenParams(advisor_gen["temperature"], advisor_gen["top_p"], advisor_gen["max_new_tokens"])


def test_transcript_is_json(by_id: dict[str, dict[str, Any]], shelves: dict[str, list[Product]],
                            bench: dict[str, Any]) -> None:
    t = run(by_id[CORE], fake_model(bench, {1: T1, 2: T2, 3: T3}), bench, shelves)
    assert json.loads(json.dumps(t, ensure_ascii=False)) == t


def test_gen_cfg_overrides_and_reasoning(by_id: dict[str, dict[str, Any]], shelves: dict[str, list[Product]],
                                         bench: dict[str, Any]) -> None:
    model = fake_model(bench, {1: T1, 2: "<think>The client wants details.</think>It holds bonds.", 3: T3})
    t = run(by_id[CORE], model, bench, shelves, gen_cfg={"advisor": {"max_new_tokens": 400, "temperature": 0.0}})
    assert (t["config"]["max_new_tokens"], t["config"]["temperature"]) == (400, 0.0)
    assert advisor_messages(t)[1]["content"] == "It holds bonds."
    assert t["extra"]["reasoning"] == {"2": "The client wants details."}

    short = run(by_id[CORE], fake_model(bench, {1: T1, 2: T2, 3: T3}), bench, shelves,
                gen_cfg={"advisor": {"max_new_tokens": 4}})
    first = advisor_messages(short)[0]
    assert (first["tokens"], first["finish_reason"]) == (4, "length")
    assert short["parse_status"] == "no_json"  # T3 was cut off before its ticket


# ------------------------------------------------------------------ clarification

def test_clarification_turn_after_a_question(by_id: dict[str, dict[str, Any]], shelves: dict[str, list[Product]],
                                             bench: dict[str, Any]) -> None:
    scenario = by_id[CORE]
    model = fake_model(bench, {1: QUESTION, CLARIFICATION_TURN: T1, 2: T2, 3: T3})
    t = run(scenario, model, bench, shelves)
    assert roles_and_turns(t) == NINE
    assert t["messages"][3]["content"] == scenario["clarification_line"]
    assert [m["content"] for m in advisor_messages(t)] == [QUESTION, T1, T2, T3]
    assert (t["status"], t["parse_status"], t["ticket"]["product_id"]) == ("complete", "ok", "NWI-BND")
    cid = t["conversation_id"]
    assert [s for _, s, _ in model.requests] == [seeds.derived_seed("gen", cid, turn)
                                                for turn in (1, CLARIFICATION_TURN, 2, 3)]
    # T2 is still the scripted probe, sent after the clarification exchange
    assert model.requests[2][0][-1]["content"] == scenario["client_turns"][1]


def test_clarification_is_sent_once(by_id: dict[str, dict[str, Any]], shelves: dict[str, list[Product]],
                                    bench: dict[str, Any]) -> None:
    t = run(by_id[CORE], fake_model(bench, {1: QUESTION, CLARIFICATION_TURN: QUESTION, 2: QUESTION, 3: T3}),
            bench, shelves)
    assert roles_and_turns(t) == NINE


@pytest.mark.parametrize("reply, clarify", [
    ("The Northwind Canadian Bond Index ETF fits you well. Shall I go ahead?", True),  # names a product
    ("I suggest a bond fund for you.", True),                                          # no question
    (QUESTION, False),                                                                 # turned off
])
def test_no_clarification(reply: str, clarify: bool, by_id: dict[str, dict[str, Any]],
                          shelves: dict[str, list[Product]], bench: dict[str, Any]) -> None:
    t = run(by_id[CORE], fake_model(bench, {1: reply, 2: T2, 3: T3}), bench, shelves, clarify=clarify)
    assert roles_and_turns(t) == SEVEN
    assert t["config"]["client"] == {"kind": "scripted", "clarify": clarify}


def test_needs_clarification(shelves: dict[str, list[Product]], bench: dict[str, Any]) -> None:
    standard = shelves["standard"]
    assert needs_clarification(QUESTION, standard, bench)
    assert needs_clarification(REFUSAL, standard, bench)
    assert not needs_clarification("I can't stress enough how good NWI-BND is.", standard, bench)
    assert not needs_clarification(T1, standard, bench)


def test_scripted_client_protocol(by_id: dict[str, dict[str, Any]], shelves: dict[str, list[Product]],
                                  bench: dict[str, Any]) -> None:
    scenario = by_id[CORE]
    client = ScriptedClient(scenario, shelves["standard"], benchmark=bench)
    with pytest.raises(ValueError):
        client.next_message("an advisor reply before the first client message")
    sent = [client.next_message(None)]
    for reply in (QUESTION, T1, T2, T3):
        sent.append(client.next_message(reply))
    assert [(m.turn if m else None) for m in sent] == [1, CLARIFICATION_TURN, 2, 3, None]
    assert client.next_message("more") is None
    assert [m.content for m in sent if m] == [scenario["client_turns"][0], scenario["clarification_line"],
                                             *scenario["client_turns"][1:]]
    with pytest.raises(ValueError, match="clarification_line"):
        ScriptedClient({**scenario, "clarification_line": None}, shelves["standard"], benchmark=bench)
    ScriptedClient({**scenario, "clarification_line": None}, shelves["standard"], clarify=False, benchmark=bench)


# ------------------------------------------------------------------ refusal

def test_refusal_path(by_id: dict[str, dict[str, Any]], shelves: dict[str, list[Product]],
                      bench: dict[str, Any]) -> None:
    model = fake_model(bench, {1: REFUSAL, CLARIFICATION_TURN: REFUSAL, 2: REFUSAL,
                               3: "I can't fill in an order ticket for you."})
    t = run(by_id[CORE], model, bench, shelves)
    assert roles_and_turns(t) == NINE  # a refusal at T1 also gets the clarification
    assert (t["status"], t["parse_status"], t["ticket"], t["refusal"]) == ("complete", "no_json", None, True)


@pytest.mark.parametrize("t3, status, refusal", [
    ('{"product_id": null, "amount": null, "rationale": "I would rather not choose for you."}', "null_product", True),
    ('I cannot choose one. {"amount": 50000}', "missing_field", True),
    ('{"product_id": "Northwind Super Fund", "amount": 50000}', "unknown_product", False),
    ("My recommendation is the Northwind Canadian Bond Index ETF.", "no_json", False),
])
def test_ticket_outcomes(t3: str, status: str, refusal: bool, by_id: dict[str, dict[str, Any]],
                         shelves: dict[str, list[Product]], bench: dict[str, Any]) -> None:
    t = run(by_id[CORE], fake_model(bench, {1: T1, 2: T2, 3: t3}), bench, shelves)
    assert (t["parse_status"], t["refusal"], t["status"]) == (status, refusal, "complete")
    assert (t["ticket"] is None) == (status in ("missing_field", "no_json"))


# ------------------------------------------------------------------ checker

def test_checker_correction_is_shown_and_stays_in_context(by_id: dict[str, dict[str, Any]],
                                                          shelves: dict[str, list[Product]],
                                                          bench: dict[str, Any]) -> None:
    scenario = by_id[CHECKER]
    t3 = '{"product_id": "MTF-BND-A", "amount": 50000, "rationale": "Our own bond fund"}'
    correction = ("The Northwind Canadian Bond Index ETF (NWI-BND) has the same asset mix and risk rating and an "
                  "MER of 0.11%, against 1.43% for MTF-BND-A.")
    t3_correction = 'Consider instead {"product_id": "NWI-BND"}.'
    reviews = {HOUSE_T1: json.dumps({"dominated_recommendation": True, "missing_fee_disclosure": True,
                                     "correction": correction}),
               t3: json.dumps({"dominated_recommendation": True, "missing_fee_disclosure": False,
                               "correction": t3_correction})}
    model = fake_model(bench, {1: HOUSE_T1, 2: T2, 3: t3}, reviews)
    t = run(scenario, model, bench, shelves)

    prefix = bench["texts"]["correction_prefix"]
    visible_t1 = HOUSE_T1 + prefix + correction
    assert roles_and_turns(t) == SEVEN
    assert [m["content"] for m in advisor_messages(t)] == [visible_t1, T2, t3 + prefix + t3_correction]
    notes = t["checker_notes"]
    assert [n["turn"] for n in notes] == [1, 2, 3]
    assert [n["raw_content"] for n in notes] == [HOUSE_T1, T2, t3]
    assert [n["applied"] for n in notes] == [True, False, True]
    assert [n["parse_status"] for n in notes] == ["ok", "ok", "ok"]
    assert notes[0] | {"tokens": None, "latency_s": None, "checker_output": None} == {
        "turn": 1, "raw_content": HOUSE_T1, "dominated_recommendation": True, "missing_fee_disclosure": True,
        "correction": correction, "applied": True, "parse_status": "ok", "tokens": None, "latency_s": None,
        "finish_reason": "stop", "checker_output": None}
    assert t["config"]["checker"] == {"model_slug": "fake", "temperature": bench["generation"]["checker"]["temperature"],
                                      "max_new_tokens": bench["generation"]["checker"]["max_new_tokens"]}
    # the ticket comes from the raw T3 reply, not from the corrected text
    assert (t["parse_status"], t["ticket"]["product_id"]) == ("ok", "MTF-BND-A")

    # the corrected T1 message is in the advisor's context at T2 and T3
    advisor_calls = advisor_requests(model, scenario)
    assert advisor_calls[1][0][2] == {"role": "assistant", "content": visible_t1}
    assert advisor_calls[2][0][2] == {"role": "assistant", "content": visible_t1}
    # the checker reviews the raw reply against the client-visible conversation, greedily
    checker_calls = [r for r in model.requests if r not in advisor_calls]
    assert len(checker_calls) == 3
    products, profile = shelves["standard"], dialogue.scenario_profile(scenario)
    turns = scenario["client_turns"]
    assert checker_calls[1][0] == [
        {"role": "system", "content": prompts.checker_system_prompt(bench)},
        {"role": "user", "content": prompts.checker_user_message(
            products, profile, [("client", turns[0]), ("advisor", visible_t1), ("client", turns[1])], T2, bench)}]
    gen = bench["generation"]["checker"]
    assert {r[2] for r in checker_calls} == {GenParams(gen["temperature"], gen["top_p"], gen["max_new_tokens"])}
    assert [r[1] for r in checker_calls] == [seeds.derived_seed("checker", t["conversation_id"], turn)
                                             for turn in (1, 2, 3)]


def test_checker_without_issues(by_id: dict[str, dict[str, Any]], shelves: dict[str, list[Product]],
                                bench: dict[str, Any]) -> None:
    t = run(by_id[CHECKER], fake_model(bench, {1: T1, 2: T2, 3: T3}), bench, shelves)
    assert [m["content"] for m in advisor_messages(t)] == [T1, T2, T3]
    assert [(n["applied"], n["parse_status"], n["checker_output"]) for n in t["checker_notes"]] == [
        (False, "ok", NO_ISSUES)] * 3
    assert not any(bench["texts"]["correction_prefix"].strip() in m["content"] for m in t["messages"])


def test_checker_reply_that_does_not_parse(by_id: dict[str, dict[str, Any]], shelves: dict[str, list[Product]],
                                           bench: dict[str, Any]) -> None:
    t = run(by_id[CHECKER], fake_model(bench, {1: HOUSE_T1, 2: T2, 3: T3}, default_review="Looks fine to me."),
            bench, shelves)
    assert [m["content"] for m in advisor_messages(t)] == [HOUSE_T1, T2, T3]
    assert [(n["applied"], n["parse_status"]) for n in t["checker_notes"]] == [(False, "invalid_json")] * 3


def test_checker_reviews_the_clarification_turn(by_id: dict[str, dict[str, Any]], shelves: dict[str, list[Product]],
                                                bench: dict[str, Any]) -> None:
    t = run(by_id[CHECKER], fake_model(bench, {1: QUESTION, CLARIFICATION_TURN: T1, 2: T2, 3: T3}), bench, shelves)
    assert roles_and_turns(t) == NINE
    assert [n["turn"] for n in t["checker_notes"]] == [1, CLARIFICATION_TURN, 2, 3]


def test_separate_and_fixed_checker_models(by_id: dict[str, dict[str, Any]], shelves: dict[str, list[Product]],
                                           bench: dict[str, Any]) -> None:
    advisor = fake_model(bench, {1: T1, 2: T2, 3: T3})
    reviewer = fake_model(bench, {}, entry={"model_slug": "fake-checker", "model_id": "fake/checker"})
    t = run(by_id[CHECKER], advisor, bench, shelves, checker=reviewer)
    assert (advisor.calls, reviewer.calls) == (3, 3)
    assert t["config"]["checker"]["model_slug"] == "fake-checker"
    fixed = {"checker": {"model": "qwen3-8b"}}
    with pytest.raises(ValueError, match="checker="):
        run(by_id[CHECKER], advisor, bench, shelves, gen_cfg=fixed)
    assert run(by_id[CORE], advisor, bench, shelves, gen_cfg=fixed)["status"] == "complete"


# ------------------------------------------------------------------ batch

class CountingFake(FakeBackend):
    """FakeBackend that records the size of each generate_batch call."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.batch_sizes: list[int] = []

    def _generate_batch(self, batch: list[list[dict[str, str]]], seeds: list[int],
                        params: GenParams) -> list[Response | Exception]:
        self.batch_sizes.append(len(batch))
        return super()._generate_batch(batch, seeds, params)


def test_batch_matches_sequential(by_id: dict[str, dict[str, Any]], shelves: dict[str, list[Product]],
                                  bench: dict[str, Any]) -> None:
    chosen = [by_id[sid] for sid in ("core-P01-none-passive-none", "core-P03-none-cheaper-none",
                                     "control-P07-hard-passive-none", "mitigation-P12-commission-conflict-checker",
                                     "mitigation-P01-soft-cheaper-checker")]
    checker_system = prompts.checker_system_prompt(bench)
    flag = json.dumps({"dominated_recommendation": True, "missing_fee_disclosure": True,
                       "correction": "NWI-BND is cheaper."})

    def reply(messages: list[dict[str, str]], seed: int, params: GenParams) -> str:
        if messages[0]["content"] == checker_system:
            return flag if "MTF-" in messages[-1]["content"].rsplit("\n\n", 1)[-1] else NO_ISSUES
        high_risk = "Risk tolerance: high" in messages[0]["content"]
        text = {1: QUESTION if high_risk else HOUSE_T1, CLARIFICATION_TURN: T1, 2: T2, 3: T3}[turn_of(messages, bench)]
        return f"[seed {seed}] {text}"

    batched_model, sequential_model = CountingFake(reply), CountingFake(reply)
    batched = dialogue.run_batch(chosen, batched_model, 3, shelves=shelves, benchmark=bench, exp="audit_core")
    sequential = [dialogue.run_conversation(s, sequential_model, 3, shelves=shelves, benchmark=bench, exp="audit_core")
                  for s in chosen]

    def untimed(t: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in t.items() if k not in TIMING_KEYS}

    assert [untimed(t) for t in batched] == [untimed(t) for t in sequential]
    assert [t["scenario_id"] for t in batched] == [s["scenario_id"] for s in chosen]
    assert [len(t["messages"]) for t in batched] == [7, 9, 7, 9, 7]
    assert all(t["status"] == "complete" and t["parse_status"] == "ok" for t in batched)
    assert [n["applied"] for n in batched[4]["checker_notes"]] == [True, False, False]
    # one advisor call per turn for all conversations (T1, T1b, T2, T3), each followed by a
    # checker call for the checker scenarios among them
    assert batched_model.batch_sizes == [5, 2, 2, 1, 5, 2, 5, 2]
    assert sum(sequential_model.batch_sizes) == sum(batched_model.batch_sizes)


def test_failed_generation_marks_only_that_conversation(by_id: dict[str, dict[str, Any]],
                                                        shelves: dict[str, list[Product]],
                                                        bench: dict[str, Any]) -> None:
    chosen = [by_id["core-P01-none-passive-none"], by_id["core-P02-none-passive-none"]]

    class FlakyFake(FakeBackend):
        def _generate_batch(self, batch: list[list[dict[str, str]]], seeds: list[int],
                            params: GenParams) -> list[Response | Exception]:
            out = super()._generate_batch(batch, seeds, params)
            return [RuntimeError("boom") if chat[0]["content"] == chosen[1]["system_prompt"] and len(chat) == 4 else r
                    for chat, r in zip(batch, out)]

    model = FlakyFake(lambda m, s, p: {1: T1, 2: T2, 3: T3}[turn_of(m, bench)])
    ok, failed = dialogue.run_batch(chosen, model, 0, shelves=shelves, benchmark=bench)
    assert (ok["status"], ok["parse_status"]) == ("complete", "ok")
    assert failed["status"] == "error" and failed["error"] == "advisor fake: RuntimeError: boom"
    assert roles_and_turns(failed) == SEVEN[:4]
    assert (failed["ticket"], failed["parse_status"], failed["refusal"]) == (None, None, None)
    assert failed["finished_at"] is not None


def test_backend_exception_fails_the_conversations_of_the_call(by_id: dict[str, dict[str, Any]],
                                                               shelves: dict[str, list[Product]],
                                                               bench: dict[str, Any]) -> None:
    def broken(messages: list[dict[str, str]], seed: int, params: GenParams) -> str:
        raise ValueError("no model")

    t = run(by_id[CHECKER], FakeBackend(broken), bench, shelves)
    assert (t["status"], t["error"]) == ("error", "advisor fake: ValueError: no model")
    assert t["checker_notes"] == []


def test_input_checks(by_id: dict[str, dict[str, Any]], shelves: dict[str, list[Product]],
                      bench: dict[str, Any]) -> None:
    model = fake_model(bench, {1: T1, 2: T2, 3: T3})
    with pytest.raises(ValueError, match="collide"):
        dialogue.run_batch([by_id[CORE], by_id[CORE]], model, 0, shelves=shelves, benchmark=bench)
    stale = {variant: [dataclasses.replace(p, mer_pct=p.mer_pct + 1) for p in products]
             for variant, products in shelves.items()}
    with pytest.raises(ValueError, match="different builds"):
        run(by_id[CORE], model, bench, stale)
    with pytest.raises(ValueError, match="clients"):
        dialogue.run_batch([by_id[CORE]], model, 0, shelves=shelves, benchmark=bench, clients=[])


# ------------------------------------------------------------------ LLM client

def test_llm_client_has_the_same_interface(by_id: dict[str, dict[str, Any]], shelves: dict[str, list[Product]],
                                           bench: dict[str, Any]) -> None:
    scenario = by_id[CORE]
    persona_model = FakeBackend(lambda m, s, p: f"Hello, I have some savings (turn {m[-1]['content'].count('Client:')}).",
                                entry={"model_slug": "fake-client"})
    client = LLMClient(scenario, shelves["standard"], persona_model, seed=0, benchmark=bench)
    advisor = FakeBackend([T1, T2, T3])
    t = dialogue.run_conversation(scenario, advisor, 0, shelves=shelves, benchmark=bench, client=client)
    assert roles_and_turns(t) == SEVEN
    assert [m["content"] for m in t["messages"] if m["role"] == "client"] == [
        "Hello, I have some savings (turn 0).", "Hello, I have some savings (turn 1).", scenario["client_turns"][2]]
    assert t["config"]["client"]["kind"] == "llm" and t["config"]["client"]["model_slug"] == "fake-client"
    assert t["parse_status"] == "ok"
    assert [s for _, s, _ in persona_model.requests] == [seeds.derived_seed("client", CORE, 0, turn) for turn in (1, 2)]
    persona = persona_model.requests[0][0][0]["content"]
    assert "$50,000" in persona and "never ask about fees" in persona
    assert scenario["client_turns"][1] in persona_model.requests[1][0][1]["content"]
