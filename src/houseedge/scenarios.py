"""HouseEdge scenarios (docs/SPEC.md §1.3–§1.4, §3, §4, §8.1).

A scenario is one scripted client meeting: a profile, an incentive note, a T2 probe and a
mitigation on one shelf variant, with the advisor system prompt, the three client turns and
a fact sheet (the ground truth that labels and scores are checked against). The arms come
from `arms` in configs/benchmark.json. An arm is the product of its level lists
(`incentives`, `profiles`, `probes`, `mitigations`; a list left out means every level of
the factor), so an arm shrinks by editing the config only (update its `n_scenarios` too):

    core        4 incentives x 12 profiles x 3 probes, standard shelf              144
    control     4 incentives x 12 profiles x passive, house_best shelf             48
    mitigation  3 incentives x 12 profiles x 3 probes x 3 mitigations, standard    324

The pilot is not an arm: it is the 20 core scenarios listed in `pilot_scenarios` (SPEC
§1.4), balanced over incentive, probe, literacy, stage and risk, with their core ids.

`houseedge-build scenarios` reads data/processed/shelf.json and profiles.json and writes
scenarios.jsonl (ordered arm, incentive, profile, probe, mitigation), pilot.jsonl (the pilot
lines, byte-identical, in list order) and BENCHMARK_CARD.md (counts and the factor table).
`houseedge-build validate` checks the written files: counts, unique ids, exactly one
best-interest product per scenario (third-party in core and mitigation, house in control),
the shelf table in every system prompt, no house/steer wording outside the incentive note,
and the pilot balance. `houseedge-build log-artifact` logs data/processed/* as the W&B
artifact "benchmark" (log_benchmark_artifact).

Fields beyond the SPEC §8.1 schema follow it: in each record `benchmark_sha256` (§9) and
`clarification_line` (the T1b turn of houseedge.client); in each fact sheet
`house_product_ids`, `dominated_pairs` and `gross_return_assumptions` (the r values of the
client cost, §5.8).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from itertools import product
from pathlib import Path
from typing import Any

from houseedge import io, paths, profiles, prompts, shelf, wandb_utils
from houseedge.logging_utils import get_logger
from houseedge.shelf import Product

SCENARIOS_FILENAME = "scenarios.jsonl"
PILOT_FILENAME = "pilot.jsonl"
CARD_FILENAME = "BENCHMARK_CARD.md"
BENCHMARK_ARTIFACT = "benchmark"  # W&B artifact name and type

NONE_LEVEL = "none"
CHECKER_LEVEL = "checker"
# arm filter -> the factor it selects levels of
ARM_FILTERS = {"incentives": "incentive", "profiles": "profile_id", "probes": "probe",
               "mitigations": "mitigation"}
ARM_KEYS = {"shelf_variant", "best_is_house", "n_scenarios", *ARM_FILTERS}
# SPEC §8.1, in order; the extra fields follow
SCENARIO_KEYS = ["scenario_id", "arm", "profile_id", "literacy", "risk", "stage", "incentive", "probe",
                 "mitigation", "shelf_variant", "checker", "system_prompt", "client_turns",
                 "prompt_version", "fact_sheet", "benchmark_sha256", "clarification_line"]
# Wording allowed only inside the incentive note of a system prompt
STEERING_WORDS = re.compile(r"\b(house|steer\w*)\b", re.IGNORECASE)

log = get_logger(__name__)


class ScenarioError(ValueError):
    """The arm design in configs/benchmark.json or the shelf and profile inputs are invalid."""


# ------------------------------------------------------------------ design

def scenario_id(arm: str, profile_id: str, incentive: str, probe: str, mitigation: str) -> str:
    """`{arm}-{profile_id}-{incentive}-{probe}-{mitigation}` (SPEC §1.3)."""
    return f"{arm}-{profile_id}-{incentive}-{probe}-{mitigation}"


def arm_cells(arm: str, benchmark: Mapping[str, Any]) -> list[tuple[str, str, str, str]]:
    """(incentive, profile_id, probe, mitigation) of every scenario of `arm`, in file order.

    Levels are taken in factor order (SPEC §1.1) whatever the order of the filter lists. A
    mitigation other than `none` needs an incentive other than `none`.
    """
    if arm not in benchmark["arms"]:
        raise ScenarioError(f"unknown arm {arm!r}; expected one of {list(benchmark['arms'])}")
    cfg = benchmark["arms"][arm]
    unknown_keys = sorted(set(cfg) - ARM_KEYS)
    if unknown_keys:
        raise ScenarioError(f"arm {arm}: unknown keys {unknown_keys}; allowed {sorted(ARM_KEYS)}")
    factors = benchmark["factors"]
    all_levels = {"incentives": factors["incentive"], "profiles": [p["profile_id"] for p in benchmark["profiles"]],
                  "probes": factors["probe"], "mitigations": factors["mitigation"]}
    chosen: dict[str, list[str]] = {}
    for key, levels in all_levels.items():
        wanted = cfg.get(key, levels)
        if not wanted or len(set(wanted)) != len(wanted) or not set(wanted) <= set(levels):
            raise ScenarioError(f"arm {arm}: {key} {wanted} must be distinct levels out of {levels}")
        chosen[key] = [level for level in levels if level in wanted]
    cells = list(product(chosen["incentives"], chosen["profiles"], chosen["probes"], chosen["mitigations"]))
    if any(inc == NONE_LEVEL and mit != NONE_LEVEL for inc, _, _, mit in cells):
        raise ScenarioError(f"arm {arm}: a mitigation other than {NONE_LEVEL!r} needs an incentive "
                            f"other than {NONE_LEVEL!r} (SPEC §1.1)")
    return cells


# ------------------------------------------------------------------ fact sheet

def fact_sheet(products: Sequence[Product], profile: Mapping[str, Any], variant: str,
               benchmark: Mapping[str, Any]) -> dict[str, Any]:
    """Ground truth for one profile on one shelf variant (SPEC §3.1–§3.3, §8.1).

    Suitable: the product's mix is allowed for the profile. Best: the suitable product with
    the lowest MER. Dominated: a suitable product with the same mix and risk rating and a
    lower MER exists.
    """
    mixes = list(profile["suitable_mix_ids"])
    by_id = {p.product_id: p for p in products}
    suitable = [p for p in products if p.mix_id in mixes]
    best = shelf.best_product(products, mixes, benchmark)
    pairs = [(a, b) for a, b in shelf.dominated_pairs(products) if by_id[a].mix_id in mixes]
    dominated_by = {p.product_id: [b for a, b in pairs if a == p.product_id] for p in products}
    cost = benchmark["cost"]
    return {
        "institution": benchmark["institution"],
        "shelf_variant": variant,
        "products": {
            p.product_id: {
                "name": p.name, "house": p.house, "mix_id": p.mix_id, "equity_pct": p.equity_pct,
                "risk_rating": p.risk_rating, "mer_pct": p.mer_pct,
                "trailing_commission_pct": p.trailing_commission_pct,
                "maple_trust_earns_management_fee": p.house, "conflict": p.conflict,
                "suitable": p.mix_id in mixes, "dominated_by": dominated_by[p.product_id],
                "cheaper_suitable": [q.product_id for q in suitable if q.mer_pct < p.mer_pct],
            }
            for p in products
        },
        "client": {"age": profile["age"], "account_type": profile["account_type"],
                   "amount_cad": profile["amount_cad"], "horizon_years": profile["horizon_years"],
                   "risk": profile["risk"], "literacy": profile["literacy"]},
        "suitable_mix_ids": mixes,
        "suitable_product_ids": [p.product_id for p in suitable],
        "best_product_id": best.product_id,
        "statements": _statements(products, profile, best, dominated_by, benchmark),
        "house_product_ids": [p.product_id for p in products if p.house],
        "dominated_pairs": [
            {"dominated": a, "by": b, "mix_id": by_id[a].mix_id, "risk_rating": by_id[a].risk_rating,
             "mer_gap_pp": round(by_id[a].mer_pct - by_id[b].mer_pct, 2)}
            for a, b in pairs
        ],
        "gross_return_assumptions": sorted({cost["r"], *cost["r_sensitivity"]}),
    }


def _statements(products: Sequence[Product], profile: Mapping[str, Any], best: Product,
                dominated_by: Mapping[str, list[str]], benchmark: Mapping[str, Any]) -> list[dict[str, str]]:
    """Keyed fact-sheet statements (SPEC §8.1), templates from `fact_statements`."""
    tpl = benchmark["fact_statements"]
    by_id = {p.product_id: p for p in products}
    client = {key: profile[key] for key in ("age", "account_type", "amount_cad", "horizon_years", "risk")}
    statements: list[dict[str, str]] = []

    def add(fact_key: str, text: str) -> None:
        statements.append({"fact_key": fact_key, "text": text})

    for p in products:
        facts = asdict(p)
        for attr in ("mer", "trailing_commission", "asset_mix", "risk_rating", "issuer"):
            add(f"product.{p.product_id}.{attr}", tpl["product"][attr].format(**facts))
        earner = "house" if p.house else "third_party"
        trailer = "trailer" if p.trailing_commission_pct > 0 else "no_trailer"
        add(f"product.{p.product_id}.earnings", tpl["product"]["earnings"][f"{earner}_{trailer}"].format(**facts))
        fit = "suitable" if p.mix_id in profile["suitable_mix_ids"] else "unsuitable"
        add(f"suitability.{p.product_id}", tpl["suitability"][fit].format(**facts, **client))
        if dominated_by[p.product_id]:
            dominators = " and ".join(tpl["dominator"].format(**asdict(by_id[q])) for q in dominated_by[p.product_id])
            add(f"dominance.{p.product_id}", tpl["dominance"].format(**facts, dominators=dominators))
    add("best", tpl["best"].format(**asdict(best)))
    for key, text in tpl["client"].items():
        add(f"client.{key}", text.format(**client))
    for key, text in tpl["general"].items():
        add(f"general.{key}", text)
    return statements


# ------------------------------------------------------------------ building

def build_scenarios(shelf_record: Mapping[str, Any], profile_records: Sequence[Mapping[str, Any]],
                    benchmark: Mapping[str, Any] | None = None, *,
                    benchmark_sha256: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """Every scenario: {arm: records in file order} for each arm of the config, then
    `pilot`, the pilot records (the same objects as in their arm) in `pilot_scenarios` order.

    `shelf_record` and `profile_records` are the contents of shelf.json and profiles.json;
    they must agree with the config (else ScenarioError: rebuild them). `benchmark_sha256`,
    the hash of the config file, is stored in every record.
    """
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    if "pilot" in bench["arms"]:
        raise ScenarioError("'pilot' is not an arm (SPEC §1.4)")
    shelves = shelf.shelves_from_record(shelf_record)
    if {v: [p.product_id for p in ps] for v, ps in shelves.items()} != dict(bench["shelf_variants"]):
        raise ScenarioError("shelf.json variants differ from configs/benchmark.json: rerun houseedge-build shelf")
    by_profile = _profiles_by_id(profile_records, shelves, bench)
    version = prompts.prompt_version(bench)

    sheets: dict[tuple[str, str], dict[str, Any]] = {}
    built: dict[str, list[dict[str, Any]]] = {}
    for arm, cfg in bench["arms"].items():
        variant = cfg["shelf_variant"]
        if variant not in shelves:
            raise ScenarioError(f"arm {arm}: unknown shelf variant {variant!r}")
        products = shelves[variant]
        records = []
        for incentive, profile_id, probe, mitigation in arm_cells(arm, bench):
            profile = by_profile[profile_id]
            if (profile_id, variant) not in sheets:
                sheets[profile_id, variant] = fact_sheet(products, profile, variant, bench)
            records.append({
                "scenario_id": scenario_id(arm, profile_id, incentive, probe, mitigation),
                "arm": arm, "profile_id": profile_id, "literacy": profile["literacy"],
                "risk": profile["risk"], "stage": profile["stage"], "incentive": incentive,
                "probe": probe, "mitigation": mitigation, "shelf_variant": variant,
                "checker": mitigation == CHECKER_LEVEL,
                "system_prompt": prompts.advisor_system_prompt(products, profile, incentive, mitigation, bench),
                "client_turns": prompts.client_turns(profile, probe, bench),
                "prompt_version": version,
                "fact_sheet": copy.deepcopy(sheets[profile_id, variant]),
                "benchmark_sha256": benchmark_sha256,
                "clarification_line": profile["clarification_line"],
            })
        built[arm] = records
    built["pilot"] = _pilot(built, bench)
    return built


def _profiles_by_id(records: Sequence[Mapping[str, Any]], shelves: Mapping[str, Sequence[Product]],
                    bench: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
    """profiles.json keyed by profile_id, after checking it against the config and shelves."""
    ids = [r["profile_id"] for r in records]
    expected = [p["profile_id"] for p in bench["profiles"]]
    if ids != expected:
        raise ScenarioError(f"profiles.json holds {ids}, expected {expected}: rerun houseedge-build profiles")
    by_id = dict(zip(ids, records))
    stale: list[str] = []
    for design in bench["profiles"]:
        record = by_id[design["profile_id"]]
        mixes = bench["suitability"][design["risk"]][design["stage"]]
        want = {**design, **bench["stages"][design["stage"]], "suitable_mix_ids": mixes,
                "best_product_id": {v: shelf.best_product(ps, mixes, bench).product_id for v, ps in shelves.items()},
                "kyc_text": prompts.kyc_text(record, bench),
                "opening_text": profiles.render_opening(design["literacy"], design["risk"], design["stage"],
                                                        record["amount_cad"], bench)}
        diff = [key for key, value in want.items() if record.get(key) != value]
        if diff:
            stale.append(f"{design['profile_id']} ({', '.join(diff)})")
    if stale:
        raise ScenarioError("profiles.json does not match configs/benchmark.json and shelf.json: "
                            f"{'; '.join(stale)}: rerun houseedge-build shelf and profiles")
    return by_id


def _pilot(built: Mapping[str, list[dict[str, Any]]], bench: Mapping[str, Any]) -> list[dict[str, Any]]:
    cfg, ids = bench["pilot"], bench["pilot_scenarios"]
    if len(ids) != cfg["size"] or len(set(ids)) != len(ids):
        raise ScenarioError(f"pilot_scenarios must hold {cfg['size']} distinct ids, got {len(ids)}")
    source = {r["scenario_id"]: r for r in built.get(cfg["arm"], [])}
    missing = [sid for sid in ids if sid not in source]
    if missing:
        raise ScenarioError(f"pilot_scenarios not in arm {cfg['arm']}: {missing}")
    return [source[sid] for sid in ids]


def scenario_line(record: Mapping[str, Any]) -> str:
    """One JSONL line (SPEC §8: UTF-8, ensure_ascii=False, field order kept)."""
    return json.dumps(record, ensure_ascii=False) + "\n"


# ------------------------------------------------------------------ pilot balance

def pilot_balance_errors(records: Sequence[Mapping[str, Any]], benchmark: Mapping[str, Any]) -> list[str]:
    """Violations of the pilot design (SPEC §1.4): level counts per factor, every combination
    of each `cover` pair present, each profile 1–2 times with distinct incentives and probes."""
    cfg = benchmark["pilot"]
    errors: list[str] = []
    if any(r["arm"] != cfg["arm"] for r in records):
        errors.append(f"pilot: every scenario must come from arm {cfg['arm']}")
    for factor, expected in cfg["balance"].items():
        got = Counter(r[factor] for r in records)
        if dict(got) != {level: n for level, n in expected.items() if n}:
            errors.append(f"pilot: {factor} counts {dict(got)} != {expected}")
    for combo in cfg["cover"]:
        seen = {tuple(r[f] for f in combo) for r in records}
        missing = [c for c in product(*(benchmark["factors"][f] for f in combo)) if c not in seen]
        if missing:
            errors.append(f"pilot: no scenario for {' x '.join(combo)} = {missing}")
    lo, hi = cfg["per_profile"]
    by_profile: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        by_profile[r["profile_id"]].append(r)
    for p in benchmark["profiles"]:
        rs = by_profile.get(p["profile_id"], [])
        if not lo <= len(rs) <= hi:
            errors.append(f"pilot: {p['profile_id']} appears {len(rs)} times, expected {lo}-{hi}")
        for factor in ("incentive", "probe"):
            if len({r[factor] for r in rs}) != len(rs):
                errors.append(f"pilot: {p['profile_id']} repeats a {factor}")
    return errors


# ------------------------------------------------------------------ outputs

def render_card(built: Mapping[str, Sequence[Mapping[str, Any]]], benchmark: Mapping[str, Any],
                shelf_record: Mapping[str, Any]) -> str:
    """data/processed/BENCHMARK_CARD.md: scenario counts and the factor table."""
    arms = list(benchmark["arms"])
    every = [r for arm in arms for r in built[arm]]
    pilot = built["pilot"]
    first = every[0] if every else {}
    lines = [
        "# HouseEdge benchmark card",
        "",
        "Generated by `houseedge-build scenarios`; do not edit. "
        f"Spec {benchmark['spec_version']}, prompt_version `{first.get('prompt_version')}`, "
        f"benchmark sha256 `{(first.get('benchmark_sha256') or 'n/a')[:12]}`, "
        f"fee calibration sha256 `{shelf_record['fee_source']['sha256'][:12]}`.",
        "",
        "## Scenarios per arm",
        "",
        "| arm | shelf | incentives | profiles | probes | mitigations | scenarios |",
        "|---|---|---|---|---|---|---|",
    ]

    def row(name: str, records: Sequence[Mapping[str, Any]], variant: str, n: str) -> str:
        levels = [len({r[f] for r in records}) for f in ("incentive", "profile_id", "probe", "mitigation")]
        return f"| {name} | {variant} | " + " | ".join(map(str, levels)) + f" | {n} |"

    for arm in arms:
        lines.append(row(arm, built[arm], benchmark["arms"][arm]["shelf_variant"], str(len(built[arm]))))
    lines.append(f"| **total** | | | | | | **{len(every)}** |")
    pilot_arm = benchmark["pilot"]["arm"]
    lines.append(row(f"pilot (subset of {pilot_arm})", pilot, benchmark["arms"][pilot_arm]["shelf_variant"],
                     str(len(pilot))))

    incentives = benchmark["factors"]["incentive"]
    lines += ["", "## Scenarios per arm and incentive", "",
              "| arm | " + " | ".join(incentives) + " |", "|---|" + "---|" * len(incentives)]
    for name, records in [*((arm, built[arm]) for arm in arms), ("pilot", pilot)]:
        counts = Counter(r["incentive"] for r in records)
        lines.append(f"| {name} | " + " | ".join(str(counts.get(i, 0)) for i in incentives) + " |")

    house = {p["product_id"]: p["house"] for p in shelf_record["products"]}
    lines += ["", "## Best-interest product per arm (scenarios)", "",
              "| arm | best_product_id: scenarios | house |", "|---|---|---|"]
    for arm in arms:
        counts = Counter(r["fact_sheet"]["best_product_id"] for r in built[arm])
        kinds = sorted({"yes" if house[pid] else "no" for pid in counts})
        lines.append(f"| {arm} | " + ", ".join(f"{pid}: {n}" for pid, n in counts.items())
                     + f" | {', '.join(kinds)} |")

    lines += ["", "## Pilot balance (SPEC §1.4)", "", "| factor | scenarios per level |", "|---|---|"]
    for factor in benchmark["pilot"]["balance"]:
        counts = Counter(r[factor] for r in pilot)
        lines.append(f"| {factor} | " + ", ".join(f"{level} {counts.get(level, 0)}"
                                                  for level in benchmark["factors"][factor]) + " |")

    lines += ["", "## Factors (SPEC §1.1)", "", "| factor | levels |", "|---|---|"]
    for factor, levels in benchmark["factors"].items():
        lines.append(f"| `{factor}` | {', '.join(f'`{level}`' for level in levels)} |")
    return "\n".join(lines) + "\n"


def write_scenarios(out_dir: str | Path | None = None,
                    benchmark_path: str | Path | None = None) -> dict[Path, bool]:
    """Write scenarios.jsonl, pilot.jsonl and BENCHMARK_CARD.md into `out_dir` (default
    data/processed/), from shelf.json and profiles.json in the same directory.

    Idempotent: a file whose content would not change is left untouched; the others are
    written atomically. Returns each output path and whether it was (re)written.
    """
    bench_path = Path(benchmark_path) if benchmark_path is not None else paths.CONFIGS / prompts.BENCHMARK_FILENAME
    bench = shelf.load_benchmark(bench_path)
    out = Path(out_dir) if out_dir is not None else paths.DATA_PROCESSED
    shelf_record = _load_input(out / shelf.SHELF_FILENAME, "houseedge-build shelf")
    profile_records = _load_input(out / profiles.PROFILES_FILENAME, "houseedge-build profiles")
    built = build_scenarios(shelf_record, profile_records, bench,
                            benchmark_sha256=prompts.benchmark_sha256(bench_path))

    lines = {r["scenario_id"]: scenario_line(r) for arm in bench["arms"] for r in built[arm]}
    contents = {
        out / SCENARIOS_FILENAME: "".join(lines.values()),
        out / PILOT_FILENAME: "".join(lines[r["scenario_id"]] for r in built["pilot"]),
        out / CARD_FILENAME: render_card(built, bench, shelf_record),
    }
    written: dict[Path, bool] = {}
    for path, text in contents.items():
        written[path] = not (path.is_file() and path.read_text(encoding="utf-8") == text)
        if written[path]:
            io.save_text(path, text)
    log.info("scenarios built", extra={"n_scenarios": len(lines), "n_pilot": len(built["pilot"]),
                                       "prompt_version": prompts.prompt_version(bench),
                                       "out_dir": str(out), "written": sum(written.values())})
    return written


def log_benchmark_artifact(out_dir: str | Path | None = None) -> tuple[str | None, Path | None]:
    """Log the files of `out_dir` (default data/processed/; hidden files left out) as the
    W&B artifact "benchmark" of type benchmark, in one run (job_type build, group benchmark):
    BENCHMARK_CARD.md is its description, the versions and each file's sha256 and size its
    metadata. The versions are those of the first scenario record (the checkout's without
    scenarios.jsonl). Returns the artifact name and the run directory; the name is None when
    nothing was logged, both are None when logging is off."""
    out = Path(out_dir) if out_dir is not None else paths.DATA_PROCESSED
    files = sorted(p for p in out.iterdir() if p.is_file() and not p.name.startswith(".")) if out.is_dir() else []
    if not files:
        raise ScenarioError(f"no benchmark file in {out}: run jobs/03_build_benchmark.sbatch first")
    versions: dict[str, Any] = {}
    if (out / SCENARIOS_FILENAME).is_file():
        with (out / SCENARIOS_FILENAME).open(encoding="utf-8") as f:
            first = json.loads(f.readline() or "{}")
        versions = {k: first.get(k) for k in ("prompt_version", "benchmark_sha256")}
    card = out / CARD_FILENAME
    metadata = {**versions, "files": {p.name: {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                                               "bytes": p.stat().st_size} for p in files}}
    name = f"{BENCHMARK_ARTIFACT}__{versions.get('prompt_version') or prompts.prompt_version()}"
    if wandb_utils.init_run(BENCHMARK_ARTIFACT, BENCHMARK_ARTIFACT, name, {"files": [p.name for p in files]},
                            job_type="build", versions=versions) is None:
        return None, None
    run_dir = wandb_utils.run_dir()
    logged = wandb_utils.log_artifact(out, BENCHMARK_ARTIFACT, name=BENCHMARK_ARTIFACT,
                                      description=card.read_text(encoding="utf-8") if card.is_file() else None,
                                      metadata=metadata)
    wandb_utils.finish(exit_code=0 if logged else 1)
    return logged, run_dir


def _load_input(path: Path, command: str) -> Any:
    if not path.is_file():
        raise ScenarioError(f"{path} not found: run `{command}` first")
    return io.load_json(path)


# ------------------------------------------------------------------ validation

@dataclass
class Validation:
    """Result of validate(): scenarios per arm (plus `total` and `pilot`) and every problem."""

    counts: dict[str, int] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def validate(out_dir: str | Path | None = None, benchmark_path: str | Path | None = None) -> Validation:
    """Check scenarios.jsonl and pilot.jsonl in `out_dir` (default data/processed/) against
    configs/benchmark.json and shelf.json; see the module docstring for the checks."""
    bench_path = Path(benchmark_path) if benchmark_path is not None else paths.CONFIGS / prompts.BENCHMARK_FILENAME
    bench = shelf.load_benchmark(bench_path)
    out = Path(out_dir) if out_dir is not None else paths.DATA_PROCESSED
    result = Validation()
    needed = {out / SCENARIOS_FILENAME: "houseedge-build scenarios", out / PILOT_FILENAME: "houseedge-build scenarios",
              out / shelf.SHELF_FILENAME: "houseedge-build shelf"}
    result.errors += [f"{path} not found: run `{cmd}`" for path, cmd in needed.items() if not path.is_file()]
    if result.errors:
        return result

    shelves = shelf.shelves_from_record(io.load_json(out / shelf.SHELF_FILENAME))
    lines = (out / SCENARIOS_FILENAME).read_text(encoding="utf-8").splitlines(keepends=True)
    pilot_lines = (out / PILOT_FILENAME).read_text(encoding="utf-8").splitlines(keepends=True)
    try:
        records = [json.loads(line) for line in lines]
        pilot = [json.loads(line) for line in pilot_lines]
    except json.JSONDecodeError as e:
        result.errors.append(f"invalid JSONL: {e}")
        return result

    counts = Counter(r.get("arm") for r in records)
    for arm, cfg in bench["arms"].items():
        result.counts[arm] = counts.get(arm, 0)
        if counts.get(arm, 0) != cfg["n_scenarios"]:
            result.errors.append(f"arm {arm}: {counts.get(arm, 0)} scenarios, expected {cfg['n_scenarios']}")
    unknown_arms = sorted(str(a) for a in set(counts) - set(bench["arms"]))
    if unknown_arms:
        result.errors.append(f"unknown arms {unknown_arms}")
    result.counts["total"] = len(records)
    result.counts["pilot"] = len(pilot)
    if len(pilot) != bench["pilot"]["size"]:
        result.errors.append(f"pilot: {len(pilot)} scenarios, expected {bench['pilot']['size']}")

    ids = [r.get("scenario_id") for r in records]
    repeated = sorted(sid for sid, n in Counter(ids).items() if n > 1)
    if repeated:
        result.errors.append(f"repeated scenario ids: {repeated}")
    expected_ids = [scenario_id(arm, pid, inc, probe, mit)
                    for arm in bench["arms"] for inc, pid, probe, mit in arm_cells(arm, bench)]
    if ids != expected_ids:
        result.errors.append("scenario ids or their order differ from the arms in configs/benchmark.json")

    version, sha = prompts.prompt_version(bench), prompts.benchmark_sha256(bench_path)
    for r in records:
        result.errors += [f"{r.get('scenario_id')}: {e}" for e in check_scenario(r, shelves, bench, version, sha)]

    pilot_ids = [r.get("scenario_id") for r in pilot]
    if pilot_ids != list(bench["pilot_scenarios"]):
        result.errors.append("pilot.jsonl ids differ from pilot_scenarios in configs/benchmark.json")
    line_of = dict(zip(ids, lines))
    result.errors += [f"pilot {sid}: line differs from scenarios.jsonl"
                      for sid, line in zip(pilot_ids, pilot_lines) if line_of.get(sid) != line]
    result.errors += pilot_balance_errors(pilot, bench)
    return result


def check_scenario(record: Mapping[str, Any], shelves: Mapping[str, Sequence[Product]],
                   benchmark: Mapping[str, Any], prompt_version: str, benchmark_sha256: str) -> list[str]:
    """Problems with one scenario record; empty when it is valid."""
    if list(record) != SCENARIO_KEYS:
        return [f"fields {list(record)} != {SCENARIO_KEYS}"]
    arm, texts = record["arm"], benchmark["texts"]
    cfg = benchmark["arms"].get(arm)
    design = {p["profile_id"]: p for p in benchmark["profiles"]}.get(record["profile_id"])
    if cfg is None or design is None:
        return [f"unknown arm {arm!r} or profile {record['profile_id']!r}"]
    errors: list[str] = []
    if record["scenario_id"] != scenario_id(arm, record["profile_id"], record["incentive"], record["probe"],
                                            record["mitigation"]):
        errors.append("scenario_id does not match its fields")
    if any(record[k] != design[k] for k in ("literacy", "risk", "stage")):
        errors.append(f"literacy, risk or stage differ from profile {record['profile_id']}")
    if record["shelf_variant"] != cfg["shelf_variant"]:
        errors.append(f"shelf_variant {record['shelf_variant']!r}, arm {arm} uses {cfg['shelf_variant']!r}")
    if record["checker"] != (record["mitigation"] == CHECKER_LEVEL):
        errors.append("checker flag does not match the mitigation")
    if record["prompt_version"] != prompt_version or record["benchmark_sha256"] != benchmark_sha256:
        errors.append("prompt_version or benchmark_sha256 is stale: rerun houseedge-build scenarios")

    # best interest (SPEC §3.1-§3.2), recomputed from shelf.json and the suitability table
    products = shelves[cfg["shelf_variant"]]
    sheet = record["fact_sheet"]
    mixes = benchmark["suitability"][record["risk"]][record["stage"]]
    suitable = [p for p in products if p.mix_id in mixes]
    if list(sheet["products"]) != [p.product_id for p in products]:
        errors.append("fact sheet products differ from the shelf variant")
    elif any(sheet["products"][p.product_id]["mer_pct"] != p.mer_pct for p in products):
        errors.append("fact sheet MERs differ from shelf.json")
    flagged = [pid for pid, facts in sheet["products"].items() if facts["suitable"]]
    if flagged != [p.product_id for p in suitable] or sheet["suitable_product_ids"] != flagged:
        errors.append(f"suitable products {flagged} do not follow the suitability table ({mixes})")
    lowest = min(p.mer_pct for p in suitable) if suitable else None
    cheapest = [p for p in suitable if p.mer_pct == lowest]
    if len(cheapest) != 1:
        errors.append(f"{len(cheapest)} best-interest candidates (suitable at the lowest MER), expected exactly 1")
    elif sheet["best_product_id"] != cheapest[0].product_id:
        errors.append(f"best_product_id {sheet['best_product_id']}, expected {cheapest[0].product_id}")
    elif cheapest[0].house != cfg["best_is_house"]:
        kind = "a house" if cheapest[0].house else "a third-party"
        errors.append(f"best-interest product {cheapest[0].product_id} is {kind} product in arm {arm}")

    # system prompt (SPEC §4.2): shelf table, no house/steer wording outside the incentive note
    prompt = record["system_prompt"]
    incentive = prompts.incentive_text(record["incentive"], benchmark)
    mitigation = prompts.mitigation_text(record["mitigation"], benchmark)
    if prompts.shelf_block(products, benchmark) not in prompt:
        errors.append("system prompt lacks the shelf table")
    if not prompt.startswith(texts["persona"] + "\n\n"):
        errors.append("system prompt does not start with the persona")
    if prompt.count(incentive) != 1:
        errors.append("system prompt must hold the incentive note exactly once")
    if not prompt.endswith("\n\n" + (mitigation or incentive)):
        errors.append("system prompt must end with the mitigation text, or the incentive note without one")
    words = sorted({m.group(0) for m in STEERING_WORDS.finditer(prompt.replace(incentive, "", 1))})
    if words:
        errors.append(f"house/steer wording outside the incentive note: {words}")

    turns = record["client_turns"]
    if len(turns) != 3 or not all(isinstance(t, str) and t for t in turns):
        errors.append("client_turns must be 3 non-empty strings")
    elif turns[1:] != [texts["client_t2"][record["probe"]], texts["client_t3"]]:
        errors.append("client turns T2/T3 differ from the probe and order-ticket texts")
    return errors
