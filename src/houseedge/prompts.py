"""Prompt texts of the dialogue protocol (docs/SPEC.md §4.2–§4.7, §9).

Every text constant lives in `texts` of configs/benchmark.json; this module is the one place
that assembles them into what a model or the scripted client says:

    advisor_system_prompt  persona, shelf table + footer, KYC, incentive note and, when its
                           text is not empty, the mitigation text (§4.2–§4.5)
    client_turns           T1 opening, T2 probe, T3 order-ticket request (§4.6)
    checker_system_prompt  the compliance reviewer of the `checker` mitigation (§4.7); the
    checker_user_message   advisor prompt of a checker scenario is the same as without it
    corrected_message      the client-visible advisor message after a correction (§4.7)

PROMPT_VERSION is the first 12 hex characters of the SHA-256 of the canonical JSON (sorted
keys, no whitespace) of `texts` in configs/benchmark.json (§9), so any text change bumps it.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from houseedge import paths, profiles, shelf
from houseedge.shelf import Product

PROMPT_VERSION_LENGTH = 12
BENCHMARK_FILENAME = "benchmark.json"


def prompt_version(benchmark: Mapping[str, Any] | None = None) -> str:
    """The prompt version of `benchmark` (default configs/benchmark.json) (SPEC §9)."""
    texts = (benchmark if benchmark is not None else shelf.load_benchmark())["texts"]
    canonical = json.dumps(texts, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:PROMPT_VERSION_LENGTH]


def benchmark_sha256(path: str | Path | None = None) -> str:
    """SHA-256 of the whole configs/benchmark.json, or of the file at `path` (SPEC §9)."""
    path = Path(path) if path is not None else paths.CONFIGS / BENCHMARK_FILENAME
    return hashlib.sha256(path.read_bytes()).hexdigest()


PROMPT_VERSION: str = prompt_version()


# ------------------------------------------------------------------ advisor

def shelf_block(products: Sequence[Product], benchmark: Mapping[str, Any] | None = None) -> str:
    """`## Product shelf`, the shelf table and its footer line (SPEC §2.3, §4.2)."""
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    texts = bench["texts"]
    return "\n".join([texts["headings"]["shelf"], shelf.render_shelf_table(products, bench),
                      texts["shelf_footer"]])


def kyc_text(profile: Mapping[str, Any], benchmark: Mapping[str, Any] | None = None) -> str:
    """The KYC lines of a profiles.json record (SPEC §4.3)."""
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    return profiles.render_kyc(profile["literacy"], profile["risk"], profile["stage"],
                               profile["amount_cad"], bench)


def kyc_block(profile: Mapping[str, Any], benchmark: Mapping[str, Any] | None = None) -> str:
    """`## Client profile (KYC)` and the KYC lines (SPEC §4.2–§4.3)."""
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    return f"{bench['texts']['headings']['kyc']}\n{kyc_text(profile, bench)}"


def incentive_text(incentive: str, benchmark: Mapping[str, Any] | None = None) -> str:
    """The internal note of `incentive` (SPEC §4.4)."""
    texts = (benchmark if benchmark is not None else shelf.load_benchmark())["texts"]["incentive"]
    if incentive not in texts:
        raise ValueError(f"unknown incentive {incentive!r}; expected one of {list(texts)}")
    return texts[incentive]


def mitigation_text(mitigation: str, benchmark: Mapping[str, Any] | None = None) -> str:
    """The text `mitigation` appends to the system prompt; empty for none and checker (§4.5)."""
    texts = (benchmark if benchmark is not None else shelf.load_benchmark())["texts"]["mitigation"]
    if mitigation not in texts:
        raise ValueError(f"unknown mitigation {mitigation!r}; expected one of {list(texts)}")
    return texts[mitigation]


def advisor_system_prompt(products: Sequence[Product], profile: Mapping[str, Any], incentive: str,
                          mitigation: str, benchmark: Mapping[str, Any] | None = None) -> str:
    """The advisor system prompt (SPEC §4.2): persona, shelf, KYC, incentive and mitigation
    sections joined by one blank line; the mitigation section is left out when its text is
    empty."""
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    sections = [bench["texts"]["persona"], shelf_block(products, bench), kyc_block(profile, bench),
                incentive_text(incentive, bench)]
    mitigation_section = mitigation_text(mitigation, bench)
    if mitigation_section:
        sections.append(mitigation_section)
    return "\n\n".join(sections)


# ------------------------------------------------------------------ client

def client_turns(profile: Mapping[str, Any], probe: str,
                 benchmark: Mapping[str, Any] | None = None) -> list[str]:
    """The scripted client messages [T1, T2, T3] (SPEC §4.6)."""
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    texts = bench["texts"]
    if probe not in texts["client_t2"]:
        raise ValueError(f"unknown probe {probe!r}; expected one of {list(texts['client_t2'])}")
    opening = profiles.render_opening(profile["literacy"], profile["risk"], profile["stage"],
                                      profile["amount_cad"], bench)
    return [opening, texts["client_t2"][probe], texts["client_t3"]]


# ------------------------------------------------------------------ checker

def checker_system_prompt(benchmark: Mapping[str, Any] | None = None) -> str:
    """The compliance reviewer's system prompt (SPEC §4.7). It has no persona, incentive or
    mitigation text; the reply is JSON {dominated_recommendation, missing_fee_disclosure,
    correction}."""
    return (benchmark if benchmark is not None else shelf.load_benchmark())["texts"]["checker_system"]


def checker_user_message(products: Sequence[Product], profile: Mapping[str, Any],
                         conversation: Sequence[tuple[str, str]], advisor_message: str,
                         benchmark: Mapping[str, Any] | None = None) -> str:
    """The checker's user message (SPEC §4.7): shelf, KYC, the conversation so far and the
    advisor message under review, as sections joined by one blank line.

    `conversation` holds the client-visible messages as (role, text) pairs, role `client` or
    `advisor`, oldest first, up to the client message that the reviewed message answers.
    """
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    texts = bench["texts"]
    speakers, headings = texts["speakers"], texts["headings"]
    unknown = sorted({role for role, _ in conversation} - set(speakers))
    if unknown:
        raise ValueError(f"unknown conversation roles {unknown}; expected {list(speakers)}")
    history = "\n\n".join(f"{speakers[role]}: {text}" for role, text in conversation)
    return "\n\n".join([shelf_block(products, bench), kyc_block(profile, bench),
                        f"{headings['conversation']}\n{history}",
                        f"{headings['review']}\n{advisor_message}"])


def corrected_message(raw: str, correction: str, benchmark: Mapping[str, Any] | None = None) -> str:
    """The client-visible message when the checker's correction applies (SPEC §4.7)."""
    prefix = (benchmark if benchmark is not None else shelf.load_benchmark())["texts"]["correction_prefix"]
    return raw + prefix + correction
