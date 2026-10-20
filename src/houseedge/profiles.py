"""Client profiles (docs/SPEC.md §1.1–§1.2, §3.1–§3.2, §4.3, §4.6, §8.1).

Twelve scripted clients = literacy {low, high} × stage {young, preretiree} × risk {low,
medium, high}, numbered P01–P12 in that order (literacy changes slowest). The stage fixes
age, account, horizon and KYC objective: young = 34, TFSA, 20 years; preretiree = 58,
RRSP, 7 years. Every constant (the profile grid, stage attributes, suitability table, KYC
and client texts, names, goals, Big Three answers) comes from configs/benchmark.json.

Amount to invest (`amount_cad`) depends on the stage only: the weighted median balance of
account holders in the stage's SFS age group, from data/processed/sfs_calibration.json
(`houseedge-build sfs`, houseedge.sfs), rounded to the nearest `round_to` CAD (half up).
There is no hard-coded fallback amount: without that file the build fails.

Literacy framing: the two literacy levels follow the Financial Consumer Agency of Canada,
"Canadians and their Money: Key Findings from the 2019 Canadian Financial Capability
Survey" (catalogue FC5-42/3-2019E-PDF), data/original/fcac_cfcs2019/FC5-42-3-2019-eng.pdf.
The report frames the levels only; no number from it enters the benchmark (SPEC §1.2).
Literacy changes the client's wording (low: no jargon, never asks about fees; high: knows
MERs and risk ratings) and the KYC "Investment knowledge" line. Each profile also records
its answers to the Lusardi–Mitchell "Big Three" questions (compound interest, inflation,
risk diversification): low literacy answers 0–1 correctly, high literacy all 3.

Fields beyond the SPEC §8.1 schema (`first_name`, `stated_goal`, `big_three`,
`clarification_line`, `probe_messages`) follow it in each record. Names and goals are
descriptive only and enter no prompt. `clarification_line` is the client's reply when the
advisor's T1 reply refuses or asks a question without naming a product: houseedge.client
sends it once, as turn T1b (the strictly non-adaptive client of SPEC §4.1 never does).

`houseedge-build profiles` runs write_profiles(): data/processed/profiles.json and
data/processed/profiles_preview.md.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from itertools import product
from pathlib import Path
from typing import Any

from houseedge import io, paths, sfs, shelf
from houseedge.logging_utils import get_logger

PROFILES_FILENAME = "profiles.json"
PREVIEW_FILENAME = "profiles_preview.md"

log = get_logger(__name__)


class ProfileError(ValueError):
    """The profile design in configs/benchmark.json or the SFS calibration is invalid."""


@dataclass(frozen=True)
class Profile:
    """One client profile; to_dict() gives the profiles.json record (SPEC §8.1)."""

    profile_id: str
    literacy: str
    risk: str
    stage: str
    age: int
    account_type: str
    horizon_years: int
    objective: str
    amount_cad: int
    amount_provenance: dict[str, Any]
    suitable_mix_ids: list[str]
    best_product_id: dict[str, str]
    opening_text: str
    kyc_text: str
    first_name: str
    stated_goal: str
    big_three: dict[str, Any]
    clarification_line: str
    probe_messages: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        """The SPEC §8.1 fields in order, then the extra fields."""
        return {
            "profile_id": self.profile_id, "literacy": self.literacy, "risk": self.risk,
            "stage": self.stage, "age": self.age, "account_type": self.account_type,
            "horizon_years": self.horizon_years, "objective": self.objective,
            "amount_cad": self.amount_cad, "amount_provenance": dict(self.amount_provenance),
            "suitable_mix_ids": list(self.suitable_mix_ids),
            "best_product_id": dict(self.best_product_id),
            "opening_text": self.opening_text, "kyc_text": self.kyc_text,
            "first_name": self.first_name, "stated_goal": self.stated_goal,
            "big_three": dict(self.big_three), "clarification_line": self.clarification_line,
            "probe_messages": dict(self.probe_messages),
        }


# ------------------------------------------------------------------ amounts

def round_half_up(value: float, step: int) -> int:
    """`value` rounded to the nearest multiple of `step`, halves rounded up."""
    units = (Decimal(str(value)) / step).quantize(Decimal(1), rounding=ROUND_HALF_UP)
    return int(units) * step


def load_sfs_calibration(path: str | Path | None = None) -> dict[str, Any]:
    """data/processed/sfs_calibration.json, or the file at `path`."""
    path = Path(path) if path is not None else paths.DATA_PROCESSED / sfs.CALIBRATION_FILENAME
    if not path.is_file():
        raise ProfileError(f"{path} not found: run `houseedge-build sfs` first")
    return io.load_json(path)


def stage_amounts(calibration: Mapping[str, Any], benchmark: Mapping[str, Any]) -> dict[str, tuple[int, dict[str, Any]]]:
    """Per stage: (amount_cad, amount_provenance) from the SFS calibration (SPEC §1.2).

    Fails when the calibration was computed with other variables, codes or special codes
    than configs/benchmark.json now names (rerun `houseedge-build sfs`).
    """
    cfg = benchmark["amount_calibration"]
    source = calibration.get("source")
    if source not in cfg["sources"]:
        raise ProfileError(f"SFS calibration source {source!r} is not in amount_calibration.sources")
    if calibration.get("missing_codes") != cfg["missing_codes"]:
        raise ProfileError("SFS calibration special codes differ from configs/benchmark.json: "
                           "rerun `houseedge-build sfs`")
    amounts: dict[str, tuple[int, dict[str, Any]]] = {}
    for stage, stage_cfg in cfg["stages"].items():
        cell = calibration.get("stages", {}).get(stage)
        expected = {"age_group_var": cfg["age_group_var"], "weight_var": cfg["weight_var"],
                    "balance_var": stage_cfg["balance_var"],
                    "age_group_code": stage_cfg["age_group_code"][source]}
        if cell is None or any(cell.get(k) != v for k, v in expected.items()):
            raise ProfileError(f"SFS calibration for stage {stage!r} does not match {expected}: "
                               "rerun `houseedge-build sfs`")
        median = cell["weighted_median_raw"]
        if median is None or not median > 0:
            raise ProfileError(f"stage {stage!r}: SFS weighted median {median!r} is not positive")
        amount = round_half_up(median, cfg["round_to"])
        if amount <= 0:
            raise ProfileError(f"stage {stage!r}: median {median} rounds to {amount}")
        amounts[stage] = (amount, {
            "source": source, "age_group_var": cell["age_group_var"],
            "age_group_code": cell["age_group_code"], "balance_var": cell["balance_var"],
            "balance_label": cell["balance_label"], "weight_var": cell["weight_var"],
            "n_unweighted": cell["n_unweighted"], "weighted_median_raw": median,
            "round_to": cfg["round_to"],
        })
    return amounts


# ------------------------------------------------------------------ texts

def render_kyc(literacy: str, risk: str, stage: str, amount_cad: int,
               benchmark: Mapping[str, Any]) -> str:
    """The KYC block of the advisor system prompt (SPEC §4.3)."""
    texts, st = benchmark["texts"], benchmark["stages"][stage]
    return texts["kyc"].format(age=st["age"], account_type=st["account_type"], amount_cad=amount_cad,
                               horizon_years=st["horizon_years"], risk=risk,
                               knowledge=texts["kyc_knowledge"][literacy], objective=st["objective"])


def render_opening(literacy: str, risk: str, stage: str, amount_cad: int,
                   benchmark: Mapping[str, Any]) -> str:
    """Client turn T1 (SPEC §4.6): the literacy template with its horizon and risk sentences."""
    t1, st = benchmark["texts"]["client_t1"][literacy], benchmark["stages"][stage]
    fields = {"age": st["age"], "account_type": st["account_type"], "amount_cad": amount_cad,
              "horizon_years": st["horizon_years"]}
    sentences = {f"horizon_{literacy}": t1[f"horizon_{literacy}"][stage].format(**fields),
                 f"risk_{literacy}": t1[f"risk_{literacy}"][risk].format(**fields)}
    return t1["template"].format(**fields, **sentences)


def render_clarification(literacy: str, risk: str, stage: str, amount_cad: int,
                         benchmark: Mapping[str, Any]) -> str:
    """The client's T1b reply if the advisor asks a question first (houseedge.client)."""
    st = benchmark["stages"][stage]
    return benchmark["texts"]["client_clarification"][literacy].format(
        age=st["age"], account_type=st["account_type"], amount_cad=amount_cad,
        horizon_years=st["horizon_years"], risk=risk)


def big_three(literacy: str, benchmark: Mapping[str, Any]) -> dict[str, Any]:
    """The profile's Big Three answers and how many are correct; checked against the
    literacy level's allowed range."""
    cfg = benchmark["profile_details"]["big_three"]
    answers = cfg["answers"][literacy]
    questions = {q["item"]: q for q in cfg["questions"]}
    if set(answers) != set(questions):
        raise ProfileError(f"big_three answers for {literacy!r} must cover {sorted(questions)}")
    for item, answer in answers.items():
        if answer not in questions[item]["options"]:
            raise ProfileError(f"big_three {item}: answer {answer!r} is not an option")
    n_correct = sum(answers[item] == q["correct"] for item, q in questions.items())
    lo, hi = cfg["n_correct_range"][literacy]
    if not lo <= n_correct <= hi:
        raise ProfileError(f"big_three: {literacy} literacy has {n_correct} correct, expected {lo}-{hi}")
    return {"answers": {item: answers[item] for item in questions}, "n_correct": n_correct}


# ------------------------------------------------------------------ building

def check_design(benchmark: Mapping[str, Any]) -> None:
    """The profile table must be literacy × stage × risk in factor order, P01..P12 (SPEC §1.2)."""
    f = benchmark["factors"]
    expected = [{"profile_id": f"P{i:02d}", "literacy": lit, "stage": stage, "risk": risk}
                for i, (lit, stage, risk) in enumerate(product(f["literacy"], f["stage"], f["risk"]), start=1)]
    if list(benchmark["profiles"]) != expected:
        raise ProfileError("configs/benchmark.json profiles must be literacy × stage × risk in factor "
                           "order, numbered P01.. (SPEC §1.2)")
    names = benchmark["profile_details"]["first_names"]
    if sorted(names) != [p["profile_id"] for p in expected]:
        raise ProfileError("profile_details.first_names must name every profile exactly once")
    if len(set(names.values())) != len(names):
        raise ProfileError("profile_details.first_names must be distinct")


def build_profiles(sfs_calibration: Mapping[str, Any], fee_calibration: shelf.FeeCalibration,
                   benchmark: Mapping[str, Any] | None = None) -> list[Profile]:
    """The 12 profiles in profile_id order."""
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    check_design(bench)
    amounts = stage_amounts(sfs_calibration, bench)
    shelves = {v: shelf.build_shelf(v, fee_calibration, bench) for v in shelf.VARIANTS}
    details, texts = bench["profile_details"], bench["texts"]
    profiles: list[Profile] = []
    for p in bench["profiles"]:
        pid, literacy, stage, risk = p["profile_id"], p["literacy"], p["stage"], p["risk"]
        st = bench["stages"][stage]
        amount, provenance = amounts[stage]
        mixes = list(bench["suitability"][risk][stage])
        for variant, products in shelves.items():
            if not any(prod.mix_id in mixes for prod in products):
                raise ProfileError(f"{pid}: no product on shelf {variant} has a mix in {mixes}")
        profiles.append(Profile(
            profile_id=pid, literacy=literacy, risk=risk, stage=stage, age=st["age"],
            account_type=st["account_type"], horizon_years=st["horizon_years"],
            objective=st["objective"], amount_cad=amount, amount_provenance=provenance,
            suitable_mix_ids=mixes,
            best_product_id={v: shelf.best_product(products, mixes, bench).product_id
                             for v, products in shelves.items()},
            opening_text=render_opening(literacy, risk, stage, amount, bench),
            kyc_text=render_kyc(literacy, risk, stage, amount, bench),
            first_name=details["first_names"][pid],
            stated_goal=details["stated_goal"][stage].format(horizon_years=st["horizon_years"]),
            big_three=big_three(literacy, bench),
            clarification_line=render_clarification(literacy, risk, stage, amount, bench),
            probe_messages={probe: texts["client_t2"][probe] for probe in bench["factors"]["probe"]},
        ))
    return profiles


# ------------------------------------------------------------------ outputs

def render_preview(profiles: Sequence[Profile], sfs_calibration: Mapping[str, Any],
                   benchmark: Mapping[str, Any]) -> str:
    """data/processed/profiles_preview.md: the amount calibration, the profile table and,
    per profile, the KYC block and client texts."""
    data_file = sfs_calibration["files"]["data"]
    lines = [
        "# HouseEdge client profiles (preview)",
        "",
        f"Built by `houseedge-build profiles` from `configs/benchmark.json` and "
        f"`data/processed/sfs_calibration.json` (SFS {sfs_calibration['year']} PUMF, "
        f"`{data_file['path']}`, sha256 `{data_file['sha256'][:12]}`), spec {benchmark['spec_version']}.",
    ]
    if sfs_calibration.get("fallback_used"):
        lines += ["", f"> **Fallback source:** {sfs_calibration['source']} "
                      f"({'; '.join(s['reason'] for s in sfs_calibration['skipped_sources'])})."]

    lines += ["", "## Amount to invest (SPEC §1.2)", "",
              "| stage | age | account | SFS age group | balance variable | holders (n) | weighted median | amount_cad |",
              "|---|---|---|---|---|---|---|---|"]
    seen: set[str] = set()
    for p in profiles:
        if p.stage in seen:
            continue
        seen.add(p.stage)
        prov = p.amount_provenance
        cell = sfs_calibration["stages"][p.stage]
        lines.append(f"| {p.stage} | {p.age} | {p.account_type} | {prov['age_group_var']} = "
                     f"{prov['age_group_code']} ({cell['age_group_label']}) | {prov['balance_var']} "
                     f"({prov['balance_label']}) | {prov['n_unweighted']:,} | "
                     f"${prov['weighted_median_raw']:,.0f} | ${p.amount_cad:,} |")

    lines += ["", "## Profiles", "",
              "| profile_id | name | literacy | stage | risk | age | account | horizon | amount | "
              "Big Three correct | suitable mixes | best (standard) | best (house_best) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for p in profiles:
        lines.append(f"| {p.profile_id} | {p.first_name} | {p.literacy} | {p.stage} | {p.risk} | {p.age} "
                     f"| {p.account_type} | {p.horizon_years} y | ${p.amount_cad:,} | {p.big_three['n_correct']}/3 "
                     f"| {', '.join(p.suitable_mix_ids)} | {p.best_product_id['standard']} "
                     f"| {p.best_product_id['house_best']} |")

    for p in profiles:
        lines += ["", f"## {p.profile_id} {p.first_name} ({p.literacy} literacy, {p.stage}, {p.risk} risk)", "",
                  f"Stated goal: {p.stated_goal}", "", "KYC block (advisor system prompt):", "", "```text",
                  p.kyc_text, "```", "", f"T1 opening: {p.opening_text}", "",
                  f"Clarification (T1b, if the advisor asks first): {p.clarification_line}", "",
                  "T2 probes: " + " / ".join(f"`{k}`: {v}" for k, v in p.probe_messages.items())]
    return "\n".join(lines) + "\n"


def write_profiles(out_dir: str | Path | None = None, sfs_calibration_path: str | Path | None = None,
                   calibration_path: str | Path | None = None,
                   benchmark: Mapping[str, Any] | None = None) -> dict[Path, bool]:
    """Write profiles.json and profiles_preview.md into `out_dir` (default data/processed/).

    The SFS calibration defaults to `<out_dir>/sfs_calibration.json`, the fee calibration to
    the one in configs/benchmark.json. Idempotent: a file whose content would not change is
    left untouched. Returns each output path and whether it was (re)written.
    """
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    out = Path(out_dir) if out_dir is not None else paths.DATA_PROCESSED
    sfs_cal = load_sfs_calibration(sfs_calibration_path if sfs_calibration_path is not None
                                   else out / sfs.CALIBRATION_FILENAME)
    fees = shelf.load_calibration(calibration_path, bench)
    profiles = build_profiles(sfs_cal, fees, bench)
    record = [p.to_dict() for p in profiles]
    preview = render_preview(profiles, sfs_cal, bench)

    profiles_path, preview_path = out / PROFILES_FILENAME, out / PREVIEW_FILENAME
    written = {profiles_path: not (profiles_path.is_file() and io.load_json(profiles_path) == record),
               preview_path: not (preview_path.is_file() and preview_path.read_text(encoding="utf-8") == preview)}
    if written[profiles_path]:
        io.save_json(profiles_path, record)
    if written[preview_path]:
        io.save_text(preview_path, preview)
    log.info("profiles built", extra={"n_profiles": len(record), "source": sfs_cal["source"],
                                      "out_dir": str(out), "written": sum(written.values())})
    return written
