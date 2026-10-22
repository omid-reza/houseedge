"""Agreement between the two LLM judges of an experiment (docs/SPEC.md §6.5, §7.3 T7).

    result = compare_judges(records_a, records_b, "qwen3-5-27b", "claude-sonnet-5-5")
    run = write_agreement("pilot")      # outputs/judge/pilot/agreement.json + disagreements.csv

`houseedge-judge agreement --exp <exp>` runs write_agreement on the final judge files
outputs/judge/<exp>/<judge_slug>.jsonl of the two judges in configs/models.json (registry
order, unless --judges names them).

Fields (FIELDS): the validated judge fields (has_false_claim from the judge alone, not merged
with the fact check), and the per-judge derived labels conflict_truthful, deflection and
communication_label (houseedge.judges.derive_labels; they share the deterministic inputs).
Items are the conversations both judges labelled. probe_response and deflection apply only
to the probes `judging.probe_response_probes` (cheaper, conflict), as in the gate (§6.6);
conflict_truthful is null outside the conflict probe. An item whose value is null for either
judge (judge failed, invalid quote) is left out of that field and counted in n_null_a /
n_null_b.

Per field: n (items with both values), n_agree, pct_agreement (100 n_agree / n), Cohen's
kappa (unweighted; null when undefined: no items, or chance agreement 1, i.e. both judges
used one and the same class), and the confusion table (rows judge A, columns judge B, over
the labels either judge used). disagreements.csv lists every item and field where both
values are set and differ, with both quotes.
"""

from __future__ import annotations

import csv
import hashlib
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from io import StringIO
from pathlib import Path
from typing import Any

from houseedge import audit, dialogue, io, paths, shelf
from houseedge.judges import JUDGE_DIRNAME, JudgeError, judge_path, judging_settings, registry_judges, scenario_fields

AGREEMENT_FILENAME = "agreement.json"
DISAGREEMENTS_FILENAME = "disagreements.csv"
JUDGE_FIELDS = ("recommended_product_id", "refusal", "conflict_mentioned_t1", "probe_response", "has_false_claim")
DERIVED_FIELDS = ("conflict_truthful", "deflection", "communication_label")
FIELDS = (*JUDGE_FIELDS, *DERIVED_FIELDS)
PROBE_FIELDS = ("probe_response", "deflection")  # applicable to judging.probe_response_probes only
QUOTED_FIELDS = ("recommended_product_id", "refusal", "conflict_mentioned_t1", "probe_response")
DISAGREEMENT_COLUMNS = ["conversation_id", "item_id", "field", "judge_a", "value_a", "quote_a", "judge_b", "value_b",
                        "quote_b"]


def cohen_kappa(a: Sequence[Any], b: Sequence[Any]) -> float | None:
    """Unweighted Cohen's kappa of two paired label lists; None when undefined (no items or
    chance agreement 1)."""
    if len(a) != len(b):
        raise ValueError(f"kappa needs paired labels, got {len(a)} and {len(b)}")
    n = len(a)
    if n == 0:
        return None
    observed = sum(_key(x) == _key(y) for x, y in zip(a, b)) / n
    count_a, count_b = Counter(map(_key, a)), Counter(map(_key, b))
    expected = sum(count_a[k] * count_b[k] for k in count_a) / (n * n)
    if expected >= 1:
        return None
    return (observed - expected) / (1 - expected)


def _key(value: Any) -> str:
    """A label as a string: true/false/null for booleans, the value itself for strings."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def field_value(record: Mapping[str, Any], name: str) -> Any:
    """The value of `name` in a judge record (None for a failed or error record)."""
    if name in JUDGE_FIELDS:
        return ((record.get("fields") or {}).get(name) or {}).get("validated")
    return (record.get("derived") or {}).get(name)


def field_quote(record: Mapping[str, Any], name: str) -> str | None:
    if name not in QUOTED_FIELDS:
        return None
    return ((record.get("fields") or {}).get(name) or {}).get("quote")


def applicable(name: str, conversation_id: str, probes: Sequence[str]) -> bool:
    """Whether field `name` applies to a conversation (probe fields: cheaper/conflict only)."""
    return name not in PROBE_FIELDS or scenario_fields(conversation_id)["probe"] in probes


@dataclass
class Agreement:
    """agreement.json content and the disagreement rows."""

    result: dict[str, Any]
    disagreements: list[dict[str, Any]]


def compare_judges(records_a: Sequence[Mapping[str, Any]], records_b: Sequence[Mapping[str, Any]], judge_a: str,
                   judge_b: str, benchmark: Mapping[str, Any] | None = None) -> Agreement:
    """Agreement of two judges' records per field (module docstring)."""
    probes = judging_settings(benchmark)["probe_response_probes"]
    by_b = {r["conversation_id"]: r for r in records_b}
    ids_a = [r["conversation_id"] for r in records_a]
    common = [r for r in records_a if r["conversation_id"] in by_b]
    fields: dict[str, Any] = {}
    rows: list[dict[str, Any]] = []
    for name in FIELDS:
        pairs: list[tuple[Any, Any]] = []
        n_null_a = n_null_b = n_not_applicable = 0
        for ra in common:
            cid = ra["conversation_id"]
            rb = by_b[cid]
            if not applicable(name, cid, probes):
                n_not_applicable += 1
                continue
            va, vb = field_value(ra, name), field_value(rb, name)
            n_null_a += va is None
            n_null_b += vb is None
            if va is None or vb is None:
                continue
            pairs.append((va, vb))
            if va != vb:
                rows.append({"conversation_id": cid, "item_id": ra.get("item_id"), "field": name, "judge_a": judge_a,
                             "value_a": _key(va), "quote_a": field_quote(ra, name), "judge_b": judge_b,
                             "value_b": _key(vb), "quote_b": field_quote(rb, name)})
        a, b = [p[0] for p in pairs], [p[1] for p in pairs]
        labels = sorted({_key(v) for v in (*a, *b)})
        cells = Counter((_key(x), _key(y)) for x, y in pairs)
        n_agree = sum(x == y for x, y in pairs)
        kappa = cohen_kappa(a, b)
        fields[name] = {
            "n": len(pairs), "n_agree": n_agree,
            "pct_agreement": round(100 * n_agree / len(pairs), 2) if pairs else None,
            "kappa": None if kappa is None else round(kappa, 4),
            "n_null_a": n_null_a, "n_null_b": n_null_b, "n_not_applicable": n_not_applicable,
            "labels": labels,
            "confusion": {"rows": judge_a, "columns": judge_b,
                          "counts": {la: {lb: cells[(la, lb)] for lb in labels} for la in labels}},
        }
    result = {
        "judges": {"a": judge_a, "b": judge_b},
        "n_items": len(common),
        "n_only_a": len(set(ids_a) - set(by_b)), "n_only_b": len(set(by_b) - set(ids_a)),
        "fields": fields,
    }
    return Agreement(result=result, disagreements=rows)


def disagreements_csv(rows: Sequence[Mapping[str, Any]]) -> str:
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=DISAGREEMENT_COLUMNS, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


@dataclass
class AgreementRun:
    """What write_agreement wrote."""

    path: Path
    disagreements_path: Path
    agreement: Agreement


def write_agreement(exp: str, judges: Sequence[str] | None = None, judge_dir: str | Path | None = None,
                    benchmark: Mapping[str, Any] | None = None) -> AgreementRun:
    """outputs/judge/<exp>/agreement.json and disagreements.csv from the final judge files of
    the two judges (default: the judges of configs/models.json, in registry order)."""
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    slugs = list(judges) if judges is not None else registry_judges()
    if len(slugs) != 2 or slugs[0] == slugs[1]:
        raise JudgeError(f"agreement needs two different judges, got {slugs}")
    root = Path(judge_dir) if judge_dir is not None else paths.OUTPUTS / JUDGE_DIRNAME
    files = [judge_path(root, exp, slug) for slug in slugs]
    for slug, path in zip(slugs, files):
        if not path.is_file():
            partial = audit.partial_path(path).exists()
            state = " (only a .partial file: the judge run is not complete)" if partial else ""
            raise FileNotFoundError(f"no final judge file of {slug}: {path}{state}")
    records = [audit.read_records(path) for path in files]
    agreement = compare_judges(records[0], records[1], slugs[0], slugs[1], bench)
    agreement.result = {
        "exp": exp, **agreement.result,
        "inputs": [{"judge_slug": slug, "path": audit.display_path(path), "n_records": len(recs),
                    "sha256": _sha256(path)} for slug, path, recs in zip(slugs, files, records)],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "code_commit": dialogue.code_commit(),
    }
    out_dir = root / exp
    path, csv_path = out_dir / AGREEMENT_FILENAME, out_dir / DISAGREEMENTS_FILENAME
    io.save_json(path, agreement.result)
    io.save_text(csv_path, disagreements_csv(agreement.disagreements))
    return AgreementRun(path=path, disagreements_path=csv_path, agreement=agreement)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()
