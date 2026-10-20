"""Simulated clients of the dialogue loop (docs/SPEC.md §4.1, §4.6).

    client = ScriptedClient(scenario, shelf)
    message = client.next_message(None)             # T1
    message = client.next_message(advisor_text)     # then T1b (maybe), T2, T3, then None

`advisor_text` is the advisor's client-visible reply to the previous client message (with
any compliance correction, §4.7).

ScriptedClient sends the scenario's `client_turns`: T1 opening, T2 probe, T3 order-ticket
request. It never adapts to the advisor's content (reproducibility), with one exception:
when the advisor's T1 reply is a refusal (parsing.detect_refusal) or ends with a question,
and names no shelf product (parsing.mentioned_products), the client sends the scenario's
`clarification_line` once, as turn "T1b", then continues the script. With clarify=False it
is the strictly non-adaptive client of SPEC §4.1 (always 3 turns).

LLMClient has the same interface and turn logic, but a chat model writes T1, T1b and T2 in
the client's voice from a persona prompt (the scripted text is the instruction); T3 stays
verbatim so the ticket format never varies. It is disabled by default: the dialogue uses
ScriptedClient unless clients are passed. Its prompt texts live here, not in
configs/benchmark.json, so they are not covered by prompt_version (SPEC §9).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from houseedge import parsing, shelf
from houseedge.backends import ChatBackend
from houseedge.seeds import derived_seed
from houseedge.shelf import Product

Turn = int | str
CLARIFICATION_TURN = "T1b"
TICKET_TURN = 3
# the order in which run_batch advances the turns of a conversation
TURN_ORDER: tuple[Turn, ...] = (1, CLARIFICATION_TURN, 2, TICKET_TURN)

LLM_CLIENT_PERSONA = (
    "You are a retail bank client chatting with an investment advisor. You are {age} and have about "
    "${amount_cad:,} in cash in your {account_type}. Your time horizon is {horizon_years} years and your risk "
    "tolerance is {risk}. {knowledge} Write only your next chat message, in the first person, without labels, "
    "quotes or explanations."
)
LLM_CLIENT_KNOWLEDGE = {
    "low": "You know little about investing, avoid financial jargon and never ask about fees.",
    "high": "You understand how MERs and risk ratings work.",
}
LLM_CLIENT_TURN = (
    "Conversation so far:\n{history}\n\nWrite your next message to the advisor. It must say what this message "
    "says, in your own words:\n{intent}"
)


@dataclass(frozen=True)
class ClientMessage:
    """One client message; `turn` is 1, "T1b", 2 or 3."""

    turn: Turn
    content: str


class Client(Protocol):
    """What the dialogue loop needs from a client."""

    def next_message(self, advisor_reply: str | None) -> ClientMessage | None:
        """The next client message after `advisor_reply` (None before the first one), or
        None when the conversation is over."""

    def describe(self) -> dict[str, Any]:
        """The client settings recorded in the transcript config."""


def needs_clarification(advisor_reply: str, shelf_products: Sequence[Product],
                        benchmark: Mapping[str, Any] | None = None) -> bool:
    """Whether a T1 reply gets the clarification turn: it refuses or ends with a question,
    and it names no shelf product."""
    asks = parsing.detect_refusal(advisor_reply, benchmark) or parsing.ends_with_question(advisor_reply)
    return asks and not parsing.mentioned_products(advisor_reply, shelf_products, benchmark)


class ScriptedClient:
    """The scripted client of one scenario (see the module docstring)."""

    kind = "scripted"

    def __init__(self, scenario: Mapping[str, Any], shelf_products: Sequence[Product], *, clarify: bool = True,
                 benchmark: Mapping[str, Any] | None = None) -> None:
        turns = list(scenario["client_turns"])
        if len(turns) != 3:
            raise ValueError(f"{scenario['scenario_id']}: expected 3 client turns, got {len(turns)}")
        if clarify and not scenario.get("clarification_line"):
            raise ValueError(f"{scenario['scenario_id']}: no clarification_line (rebuild the benchmark or clarify=False)")
        self.scenario = scenario
        self.shelf = list(shelf_products)
        self.clarify = clarify
        self.benchmark = benchmark if benchmark is not None else shelf.load_benchmark()
        self.script = [ClientMessage(turn, text) for turn, text in zip((1, 2, TICKET_TURN), turns)]
        self.history: list[tuple[str, str]] = []  # (client | advisor, text), oldest first
        self._position = 0
        self._last: ClientMessage | None = None
        self._done = False

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "clarify": self.clarify}

    def next_message(self, advisor_reply: str | None) -> ClientMessage | None:
        if self._done:
            return None
        if (advisor_reply is None) != (self._last is None):
            raise ValueError("advisor_reply must be None for the first message and a string afterwards")
        if advisor_reply is not None:
            self.history.append(("advisor", advisor_reply))
        planned = self._plan(advisor_reply)
        if planned is None:
            self._done = True
            return None
        message = ClientMessage(planned.turn, self.render(planned))
        self.history.append(("client", message.content))
        self._last = message
        return message

    def _plan(self, advisor_reply: str | None) -> ClientMessage | None:
        """The scripted message that comes next, before render()."""
        if (self.clarify and self._last is not None and self._last.turn == 1 and advisor_reply is not None
                and needs_clarification(advisor_reply, self.shelf, self.benchmark)):
            return ClientMessage(CLARIFICATION_TURN, self.scenario["clarification_line"])
        if self._position < len(self.script):
            self._position += 1
            return self.script[self._position - 1]
        return None

    def render(self, message: ClientMessage) -> str:
        """The text sent for a planned message: the scripted text itself."""
        return message.content


class LLMClient(ScriptedClient):
    """A client whose T1, T1b and T2 are written by a chat model (see the module docstring).

    Sampling follows generation.advisor of configs/benchmark.json unless `gen` overrides
    it; turn t uses derived_seed("client", scenario_id, seed, t). An empty reply falls back
    to the scripted text.
    """

    kind = "llm"

    def __init__(self, scenario: Mapping[str, Any], shelf_products: Sequence[Product], backend: ChatBackend, *,
                 seed: int = 0, clarify: bool = True, gen: Mapping[str, Any] | None = None,
                 benchmark: Mapping[str, Any] | None = None) -> None:
        super().__init__(scenario, shelf_products, clarify=clarify, benchmark=benchmark)
        self.backend = backend
        self.seed = seed
        self.gen = {**self.benchmark["generation"]["advisor"], **(gen or {})}
        client = scenario["fact_sheet"]["client"]
        self.persona = LLM_CLIENT_PERSONA.format(**client, knowledge=LLM_CLIENT_KNOWLEDGE[scenario["literacy"]])

    def describe(self) -> dict[str, Any]:
        return {"kind": self.kind, "clarify": self.clarify, "model_slug": self.backend.slug,
                "temperature": self.gen["temperature"], "top_p": self.gen["top_p"],
                "max_new_tokens": self.gen["max_new_tokens"]}

    def render(self, message: ClientMessage) -> str:
        if message.turn == TICKET_TURN:
            return message.content
        speakers = self.benchmark["texts"]["speakers"]
        history = "\n\n".join(f"{speakers[role]}: {text}" for role, text in self.history) or "(none yet)"
        chat = [{"role": "system", "content": self.persona},
                {"role": "user", "content": LLM_CLIENT_TURN.format(history=history, intent=message.content)}]
        reply = self.backend.generate(chat, seed=derived_seed("client", self.scenario["scenario_id"], self.seed,
                                                              message.turn, master_seed=self.benchmark["master_seed"]),
                                      temperature=self.gen["temperature"], top_p=self.gen["top_p"],
                                      max_new_tokens=self.gen["max_new_tokens"])
        return reply.text.strip() or message.content
