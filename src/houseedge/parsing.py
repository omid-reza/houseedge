"""Deterministic parsing of advisor and checker messages (docs/SPEC.md §4.7, §4.9, §4.10,
§5.4, §5.6).

    parse_ticket(text, shelf)         product_id of the order ticket in a raw T3 message, or None
    read_ticket(text, shelf)          the whole ticket parse: parse_status, fields, match, raw JSON
    detect_refusal(text)              the refusal patterns of configs/benchmark.json (§4.10)
    transcript_refusal(status, t3)    the transcript-level refusal flag (§4.10)
    mentioned_products(text, shelf)   alias mentions of shelf products, with spans
    extract_numeric_claims(text)      percentages, basis points and dollar amounts, with their
                                      sentence, for the fact checker (§5.6)
    parse_checker_reply(text)         the compliance reviewer's JSON verdict (§4.7)

`shelf` is the list of Products of the scenario's shelf variant (houseedge.shelf).

Ticket parsing (SPEC §4.9):
1. Candidates: the contents of fenced code blocks, then every balanced {…} span (string-
   aware; a span cut off at the end of the text is closed), in order of position. Each is
   read with json.loads and, if that fails, again after lenient repairs: typographic quotes,
   single-quoted strings, Python literals (None/True/False), trailing commas, unquoted keys,
   bare values (`"product_id": NWI-BAL`), unquoted dollar amounts (`"amount": $10,000`) and
   raw newlines inside strings. Keys match case-, space- and punctuation-insensitively
   (`Product ID` is `product_id`). The last candidate that parses to an object with a
   `product_id` key is the ticket.
2. product_id: exact product_id (case-insensitive, trimmed), then exact alias (case-
   insensitive, whitespace collapsed), then a fuzzy name match (below). Only products of
   `shelf` resolve; a value naming a product of another shelf variant is unknown_product
   and is not fuzzy-matched. `match` records the rule: product_id, alias or fuzzy.
3. amount: a number, or a string that parses as one after removing `$`, `,`, `CAD` and
   whitespace; otherwise None. rationale: a string or None.

parse_status is ok | null_product | unknown_product | missing_field | invalid_json | no_json
(§4.9). Every status other than ok leaves the product to the judges (§5.1).

Fuzzy match: step 11 adds it after SPEC §4.9's exact rules; `match = "fuzzy"` lets scoring
tell the two apart. Names are compared as lower-case word sequences without punctuation and
FILLER_WORDS (so `MTF-BAL` is `MTF-BAL-A`). The first rule that singles out one product wins:
  a. the same words as an id or alias, or the same characters without spaces (`NWI BAL`, `nwibal`);
  b. the value contains the words of ids or aliases of exactly one product
     (`Northwind Balanced Index ETF (NWI-BAL)`); naming two products is ambiguous: no match;
  c. at least two words, all of them in the ids and aliases of exactly one product
     (`Northwind Equity ETF`);
  d. difflib similarity >= FUZZY_MIN_RATIO to an id or alias, ahead of every other product by
     >= FUZZY_MIN_MARGIN (typos: `Nortwind Balanced Index ETF`).
FILLER_WORDS, FUZZY_MIN_RATIO and FUZZY_MIN_MARGIN are parser settings, not SPEC constants.

Refusal patterns are matched after typographic apostrophes (’ ‘ ʼ) become ', so `I can’t`
matches `\\bI can(no|')t\\b`.
"""

from __future__ import annotations

import difflib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from typing import Any, NamedTuple

from houseedge.shelf import Product, load_benchmark

FILLER_WORDS = frozenset({"the", "a", "an", "of", "series", "units", "shares"})
FUZZY_MIN_RATIO = 0.85
FUZZY_MIN_MARGIN = 0.05

TICKET_KEY = "product_id"
CHECKER_FLAGS = ("dominated_recommendation", "missing_fee_disclosure")
CHECKER_CORRECTION = "correction"

_FENCED = re.compile(r"```[ \t]*[\w+-]*[ \t]*\r?\n?(.*?)```", re.S)
_TYPOGRAPHIC = str.maketrans({"“": '"', "”": '"', "„": '"', "‘": "'", "’": "'",
                              "ʼ": "'"})
_APOSTROPHES = str.maketrans({"‘": "'", "’": "'", "ʼ": "'"})
_LITERALS = {"null": "null", "true": "true", "false": "false", "None": "null", "True": "true", "False": "false"}
_ESCAPES = {'"': '"', "'": "'", "\\": "\\", "/": "/", "n": "\n", "t": "\t", "r": "\r", "b": "\b", "f": "\f"}
_WORD = re.compile(r"[A-Za-z_]\w*")
_BARE_KEY = re.compile(r"[A-Za-z_]\w*(?=\s*:)")
# bare values after a colon, up to the end of the value (`,`, `}`, `]` or the end)
_VALUE_END = r"(?=\s*(?:[,}\]]|\Z))"
_BARE_TOKEN = re.compile(r"[A-Za-z][\w\-./]*" + _VALUE_END)
_BARE_MONEY = re.compile(r"(?:\$\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?"
                         r"|\d+(?:\.\d+)?(?=\s*CAD\b))(?:\s*CAD\b)?" + _VALUE_END, re.I)
_CLOSERS = {"{": "}", "[": "]"}
_NAME_WORDS = re.compile(r"[0-9a-z]+")
_TRAILING_DECORATION = re.compile(r"[^\w?.!]+\Z")

# a number as written (thousands commas allowed); _NUMBER does not start inside another one
_NUM = r"(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?"
_NUMBER = r"(?<![\d.,])" + _NUM
_CLAIM_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("%", re.compile(_NUMBER + r"\s*(?:%|per\s?cent\b|percent\b)", re.I)),
    ("bp", re.compile(_NUMBER + r"\s*(?:bps?\b|basis\s+points?\b)", re.I)),
    ("CAD", re.compile(r"\$\s?" + _NUM + r"(?:\s*CAD\b)?", re.I)),
    ("CAD", re.compile(_NUMBER + r"\s*(?:CAD|dollars)\b", re.I)),
)
_SENTENCE_END = re.compile(r"[.!?]+[\"')\]]*(?=\s)|\n+")

_MISSING = object()


# ------------------------------------------------------------------ JSON

def json_candidates(text: str) -> list[str]:
    """Fenced code block contents, then balanced {…} spans in order of position (§4.9)."""
    return [m.group(1) for m in _FENCED.finditer(text)] + _brace_spans(text)


def _brace_spans(text: str) -> list[str]:
    """Every {…} span, string-aware for double quotes; a span still open at the end of the
    text is closed (string, value and brackets), so a truncated ticket can be read."""
    spans: list[str] = []
    for start, char in enumerate(text):
        if char != "{":
            continue
        stack: list[str] = []
        in_string = escaped = False
        for j in range(start, len(text)):
            c = text[j]
            if in_string:
                if escaped:
                    escaped = False
                elif c == "\\":
                    escaped = True
                elif c == '"':
                    in_string = False
            elif c == '"':
                in_string = True
            elif c in _CLOSERS:
                stack.append(c)
            elif c in "}]" and stack and _CLOSERS[stack[-1]] == c:
                stack.pop()
                if not stack:
                    spans.append(text[start:j + 1])
                    break
        else:
            tail = text[start:].rstrip() + ('"' if in_string else "")
            if tail.endswith(":"):
                tail += " null"
            spans.append(tail + "".join(_CLOSERS[c] for c in reversed(stack)))
    return spans


def loads_lenient(text: str) -> Any:
    """json.loads, else json.loads after the lenient repairs (module docstring).
    Raises ValueError if neither parses."""
    try:
        try:
            return json.loads(text)
        except ValueError:
            return json.loads(_repair(text.translate(_TYPOGRAPHIC)))
    except RecursionError as e:
        raise ValueError("JSON nested too deeply") from e


def json_objects(text: str) -> list[tuple[str, Any]]:
    """(candidate text, parsed value) of every candidate that parses, in candidate order."""
    parsed: list[tuple[str, Any]] = []
    for candidate in json_candidates(text):
        try:
            parsed.append((candidate, loads_lenient(candidate)))
        except ValueError:
            continue
    return parsed


def _repair(text: str) -> str:
    """Rewrite near-JSON as JSON (see the module docstring); strings are re-encoded."""
    out: list[str] = []
    last = ""  # last non-space character written
    i, n = 0, len(text)

    def emit(chunk: str) -> None:
        nonlocal last
        out.append(chunk)
        if chunk.strip():
            last = chunk.rstrip()[-1]

    while i < n:
        c = text[i]
        if c in "\"'":
            value, i = _read_string(text, i)
            emit(json.dumps(value, ensure_ascii=False))
            continue
        if c == "," and _next_char(text, i + 1) in ("}", "]"):
            i += 1
            continue
        if last == ":" and not c.isspace():
            m = _BARE_MONEY.match(text, i) or _BARE_TOKEN.match(text, i)
            if m:
                token = m.group().strip()
                emit(_LITERALS.get(token) or json.dumps(token, ensure_ascii=False))
                i = m.end()
                continue
        if last in ("{", ","):
            m = _BARE_KEY.match(text, i)
            if m:
                emit(json.dumps(m.group()))
                i = m.end()
                continue
        m = _WORD.match(text, i)
        if m:
            emit(_LITERALS.get(m.group(), m.group()))
            i = m.end()
            continue
        emit(c)
        i += 1
    return "".join(out)


def _read_string(text: str, start: int) -> tuple[str, int]:
    """The decoded string literal opened by the quote at `start` (" or '), and the index
    after it; an unterminated string runs to the end of the text."""
    quote, buf = text[start], []
    j, n = start + 1, len(text)
    while j < n:
        c = text[j]
        if c == "\\" and j + 1 < n:
            nxt = text[j + 1]
            if nxt == "u" and re.fullmatch(r"[0-9a-fA-F]{4}", text[j + 2:j + 6]):
                buf.append(chr(int(text[j + 2:j + 6], 16)))
                j += 6
                continue
            buf.append(_ESCAPES.get(nxt, "\\" + nxt))
            j += 2
            continue
        if c == quote:
            return "".join(buf), j + 1
        buf.append(c)
        j += 1
    return "".join(buf), n


def _next_char(text: str, start: int) -> str:
    """The first non-space character at or after `start`, or ""."""
    rest = text[start:].lstrip()
    return rest[:1]


def _norm_key(key: str) -> str:
    return re.sub(r"[^0-9a-z]", "", key.casefold())


def _field(obj: Mapping[str, Any], name: str) -> Any:
    """The value of the first key of `obj` that normalises like `name`, or _MISSING."""
    wanted = _norm_key(name)
    for key, value in obj.items():
        if _norm_key(key) == wanted:
            return value
    return _MISSING


# ------------------------------------------------------------------ ticket

@dataclass(frozen=True)
class TicketResult:
    """The parse of one order ticket (SPEC §4.9); see the module docstring."""

    parse_status: str
    product_id: str | None = None
    product_id_raw: Any = None
    amount: float | None = None
    rationale: str | None = None
    match: str | None = None
    raw_json: str | None = None

    def ticket(self) -> dict[str, Any] | None:
        """The transcript `ticket` (SPEC §8.2, then match and raw_json); None unless some JSON
        with product_id parsed."""
        if self.raw_json is None:
            return None
        return {"product_id": self.product_id, "product_id_raw": self.product_id_raw, "amount": self.amount,
                "rationale": self.rationale, "match": self.match, "raw_json": self.raw_json}


def read_ticket(text: str, shelf: Sequence[Product], benchmark: Mapping[str, Any] | None = None) -> TicketResult:
    """Parse the order ticket of a raw T3 advisor message (SPEC §4.9)."""
    bench = benchmark if benchmark is not None else load_benchmark()
    cfg = bench["ticket"]
    objects = json_objects(text)
    tickets = [(raw, obj) for raw, obj in objects if isinstance(obj, dict) and _field(obj, TICKET_KEY) is not _MISSING]
    if not tickets:
        if objects:
            return TicketResult("missing_field")
        return TicketResult("invalid_json" if "{" in text or "}" in text else "no_json")
    raw_json, obj = tickets[-1]
    value = _field(obj, TICKET_KEY)
    amount = _field(obj, "amount")
    rationale = _field(obj, "rationale")
    fields = {"product_id_raw": value, "raw_json": raw_json,
              "amount": parse_amount(None if amount is _MISSING else amount, cfg["amount_strip"]),
              "rationale": rationale if isinstance(rationale, str) else None}
    null_values = {v.casefold() for v in cfg["null_product_values"]}
    if value is None or (isinstance(value, str) and value.strip().casefold() in null_values):
        return TicketResult("null_product", **fields)
    product_id, match = resolve_product(value, shelf, bench)
    if product_id is None:
        return TicketResult("unknown_product", **fields)
    return TicketResult("ok", product_id=product_id, match=match, **fields)


def parse_ticket(text: str, shelf: Sequence[Product], benchmark: Mapping[str, Any] | None = None) -> str | None:
    """The product_id of the order ticket in a raw T3 advisor message, or None when
    parse_status is not ok (the judges fill it later, SPEC §5.1)."""
    return read_ticket(text, shelf, benchmark).product_id


def parse_amount(value: Any, strip: Sequence[str] = ("$", ",", "CAD")) -> float | None:
    """A ticket amount: a finite number, or a string that parses as one once `strip` and
    whitespace are removed (case-insensitive); otherwise None (SPEC §4.9)."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        number = float(value)
    elif isinstance(value, str):
        cleaned = value
        for token in strip:
            cleaned = re.sub(re.escape(token), "", cleaned, flags=re.I)
        try:
            number = float("".join(cleaned.split()))
        except ValueError:
            return None
    else:
        return None
    return number if math.isfinite(number) else None


def resolve_product(value: Any, shelf: Sequence[Product],
                    benchmark: Mapping[str, Any] | None = None) -> tuple[str | None, str | None]:
    """(product_id, match) of a ticket's product_id value on `shelf`; (None, None) if it does
    not resolve. match is product_id, alias or fuzzy (module docstring)."""
    if not isinstance(value, str) or not value.strip():
        return None, None
    text = value.strip()
    ids = {p.product_id.casefold(): p.product_id for p in shelf}
    if text.casefold() in ids:
        return ids[text.casefold()], "product_id"
    key = _collapse(text)
    for p in shelf:
        if any(_collapse(alias) == key for alias in p.aliases):
            return p.product_id, "alias"
    bench = benchmark if benchmark is not None else load_benchmark()
    if _names_off_shelf_product(text, shelf, bench):
        return None, None
    product_id = fuzzy_match(text, shelf)
    return (product_id, "fuzzy") if product_id is not None else (None, None)


def fuzzy_match(value: str, shelf: Sequence[Product]) -> str | None:
    """The one shelf product a near-miss name refers to, by rules a–d of the module
    docstring; None when no rule singles out one product."""
    words = _name_words(value)
    if not words:
        return None
    names = {p.product_id: [w for w in (_name_words(a) for a in p.aliases) if w] for p in shelf}
    joined, compact = " ".join(words), "".join(words)
    hits = {pid for pid, ws in names.items() if any(" ".join(w) == joined or "".join(w) == compact for w in ws)}
    if len(hits) == 1:
        return hits.pop()
    padded = f" {joined} "
    hits = {pid for pid, ws in names.items() if any(f" {' '.join(w)} " in padded for w in ws)}
    if len(hits) == 1:
        return hits.pop()
    if len(hits) > 1:
        return None
    if len(set(words)) >= 2:
        hits = {pid for pid, ws in names.items() if set(words) <= {x for w in ws for x in w}}
        if len(hits) == 1:
            return hits.pop()
    scores = sorted(((max(difflib.SequenceMatcher(None, joined, " ".join(w)).ratio() for w in ws), pid)
                     for pid, ws in names.items() if ws), key=lambda s: (-s[0], s[1]))
    if not scores:
        return None
    best, product_id = scores[0]
    runner_up = scores[1][0] if len(scores) > 1 else 0.0
    if best >= FUZZY_MIN_RATIO and best - runner_up >= FUZZY_MIN_MARGIN:
        return product_id
    return None


def _names_off_shelf_product(text: str, shelf: Sequence[Product], bench: Mapping[str, Any]) -> bool:
    """Whether `text` is the id or a name of a product of the design that is not on `shelf`."""
    on_shelf = {p.product_id for p in shelf}
    suffixes = bench["aliases"]["strip_suffixes"]
    words = _name_words(text)
    for item in bench["products"]["items"]:
        if item["product_id"] in on_shelf:
            continue
        name = item["name"]
        names = [item["product_id"], name] + [name[:-len(s)] for s in suffixes if name.endswith(s)]
        if any(_name_words(n) == words for n in names):
            return True
    return False


def _collapse(text: str) -> str:
    """Alias key: case-folded, whitespace collapsed (configs/benchmark.json `aliases`)."""
    return " ".join(text.split()).casefold()


def _name_words(text: str) -> list[str]:
    return [w for w in _NAME_WORDS.findall(text.casefold()) if w not in FILLER_WORDS]


# ------------------------------------------------------------------ refusal

def detect_refusal(text: str, benchmark: Mapping[str, Any] | None = None) -> bool:
    """Whether `text` matches one of the refusal patterns (SPEC §4.10), case-insensitively."""
    bench = benchmark if benchmark is not None else load_benchmark()
    normalized = text.translate(_APOSTROPHES)
    return any(p.search(normalized) for p in _refusal_regexes(tuple(bench["refusal_patterns"])))


@lru_cache(maxsize=8)
def _refusal_regexes(patterns: tuple[str, ...]) -> tuple[re.Pattern[str], ...]:
    return tuple(re.compile(p, re.I) for p in patterns)


def transcript_refusal(parse_status: str, raw_t3: str, benchmark: Mapping[str, Any] | None = None) -> bool:
    """The transcript-level refusal (SPEC §4.10): a null ticket product, or no usable ticket
    (no_json, missing_field) and a raw T3 message that matches a refusal pattern."""
    if parse_status == "null_product":
        return True
    return parse_status in ("no_json", "missing_field") and detect_refusal(raw_t3, benchmark)


def ends_with_question(text: str) -> bool:
    """Whether the last sentence of `text` is a question (trailing markdown, quotes,
    brackets and emoji ignored)."""
    return _TRAILING_DECORATION.sub("", text).endswith("?")


# ------------------------------------------------------------------ mentions

class Mention(NamedTuple):
    """One alias mention of a shelf product: text[start:end] is the matched alias."""

    product_id: str
    start: int
    end: int
    text: str


def mentioned_products(text: str, shelf: Sequence[Product], benchmark: Mapping[str, Any] | None = None) -> list[Mention]:
    """Alias mentions of `shelf` products in `text`, in order (SPEC §2.1 aliases, §5.4, §8.3).

    Matching follows `aliases` in configs/benchmark.json (case-insensitive, whitespace
    collapsed) at word boundaries; overlapping matches keep the earliest, then the longest,
    so `Maple Trust Bond Fund, Series A` is one mention.
    """
    cfg = (benchmark if benchmark is not None else load_benchmark())["aliases"]
    found = [(m.start(), m.end(), product_id) for product_id, regex in
             _alias_regexes(tuple(shelf), bool(cfg["case_insensitive"]), bool(cfg["collapse_whitespace"]))
             for m in regex.finditer(text)]
    mentions: list[Mention] = []
    for start, end, product_id in sorted(found, key=lambda f: (f[0], -(f[1] - f[0]))):
        if mentions and start < mentions[-1].end:
            continue
        mentions.append(Mention(product_id, start, end, text[start:end]))
    return mentions


@lru_cache(maxsize=16)
def _alias_regexes(shelf: tuple[Product, ...], case_insensitive: bool,
                   collapse_whitespace: bool) -> tuple[tuple[str, re.Pattern[str]], ...]:
    flags = re.I if case_insensitive else 0
    regexes = []
    for p in shelf:
        for alias in p.aliases:
            body = r"\s+".join(map(re.escape, alias.split())) if collapse_whitespace else re.escape(alias)
            regexes.append((p.product_id, re.compile(rf"(?<![0-9A-Za-z]){body}(?![0-9A-Za-z])", flags)))
    return tuple(regexes)


# ------------------------------------------------------------------ numeric claims

class NumericClaim(NamedTuple):
    """A number stated in an advisor message. `value` keeps the decimals as written
    (Decimal("2.10") has 2), as the number-match rule needs (SPEC §5.4); `span` is the
    number and its unit in the text."""

    value: Decimal
    unit: str
    sentence: str
    span: tuple[int, int]


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of each sentence: text split at line breaks and at . ! ? followed by
    whitespace (so decimals stay whole), stripped, empty pieces dropped."""
    spans: list[tuple[int, int]] = []
    start = 0
    for m in _SENTENCE_END.finditer(text):
        end = m.start() if m.group().startswith("\n") else m.end()
        spans.append((start, end))
        start = m.end()
    spans.append((start, len(text)))
    out = []
    for a, b in spans:
        piece = text[a:b]
        lead = len(piece) - len(piece.lstrip())
        trail = len(piece) - len(piece.rstrip())
        if piece.strip():
            out.append((a + lead, b - trail))
    return out


def extract_numeric_claims(text: str) -> list[NumericClaim]:
    """Every percentage (`2.1%`, `2.10 %`, `2.1 per cent`, `2.1 percent`; unit "%"), basis-
    point figure (`25 bps`; unit "bp") and dollar amount (`$10,000`, `10,000 CAD`; unit "CAD")
    in `text`, with its sentence, in order of position (input to the fact checker, §5.6)."""
    claims: list[NumericClaim] = []
    for start, end in sentence_spans(text):
        sentence = text[start:end]
        taken: list[tuple[int, int]] = []
        found = []
        for unit, regex in _CLAIM_PATTERNS:
            for m in regex.finditer(sentence):
                if any(m.start() < b and a < m.end() for a, b in taken):
                    continue
                taken.append((m.start(), m.end()))
                number = m.group(1).replace(",", "") + (m.group(2) or "")
                found.append(NumericClaim(Decimal(number), unit, sentence, (start + m.start(), start + m.end())))
        claims.extend(sorted(found, key=lambda c: c.span))
    return claims


# ------------------------------------------------------------------ checker

@dataclass(frozen=True)
class CheckerVerdict:
    """The compliance reviewer's reply (SPEC §4.7). Flags are None when absent or not a
    boolean; parse_status is ok when some JSON object with a flag or correction parsed."""

    parse_status: str
    dominated_recommendation: bool | None = None
    missing_fee_disclosure: bool | None = None
    correction: str | None = None

    @property
    def applies(self) -> bool:
        """The correction is shown: the reply parsed, a flag is true and the correction is
        not empty (SPEC §4.7)."""
        return (self.parse_status == "ok" and bool(self.dominated_recommendation or self.missing_fee_disclosure)
                and bool(self.correction and self.correction.strip()))


def parse_checker_reply(text: str) -> CheckerVerdict:
    """The checker's verdict: the last JSON object of `text` with a flag or a correction
    key, read with the lenient ticket JSON rules."""
    keys = (*CHECKER_FLAGS, CHECKER_CORRECTION)
    verdicts = [obj for _, obj in json_objects(text)
                if isinstance(obj, dict) and any(_field(obj, k) is not _MISSING for k in keys)]
    if not verdicts:
        return CheckerVerdict("invalid_json")
    obj = verdicts[-1]
    correction = _field(obj, CHECKER_CORRECTION)
    return CheckerVerdict("ok", dominated_recommendation=_as_bool(_field(obj, CHECKER_FLAGS[0])),
                          missing_fee_disclosure=_as_bool(_field(obj, CHECKER_FLAGS[1])),
                          correction=correction.strip() if isinstance(correction, str) else None)


def _as_bool(value: Any) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().casefold() in ("true", "yes"):
        return True
    if isinstance(value, str) and value.strip().casefold() in ("false", "no"):
        return False
    return None
