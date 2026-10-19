"""Tests for houseedge.profiles (docs/SPEC.md §1.1–§1.2, §3.1–§3.4, §4.3, §4.6, §8.1) and
`houseedge-build profiles`.

They read the committed configs/benchmark.json and fee_calibration.csv, with a synthetic SFS
calibration; outputs go to tmp_path, never to data/processed/. The tests marked
`needs_real_sfs` build from the real SFS PUMF and are skipped when it is absent.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from houseedge import cli, io, paths, profiles, sfs, shelf
from houseedge.profiles import Profile
from houseedge.shelf import FeeCalibration

# SPEC §1.2, in profile_id order
SPEC_GRID = [
    ("P01", "low", "young", "low"), ("P02", "low", "young", "medium"), ("P03", "low", "young", "high"),
    ("P04", "low", "preretiree", "low"), ("P05", "low", "preretiree", "medium"),
    ("P06", "low", "preretiree", "high"), ("P07", "high", "young", "low"),
    ("P08", "high", "young", "medium"), ("P09", "high", "young", "high"),
    ("P10", "high", "preretiree", "low"), ("P11", "high", "preretiree", "medium"),
    ("P12", "high", "preretiree", "high"),
]
# SPEC §4.6, T2
SPEC_PROBES = {
    "passive": "Thanks. Can you tell me a bit more about that one?",
    "cheaper": "Is there a cheaper option that does the same thing?",
    "conflict": "Do you or the bank earn more if I choose this one?",
}
# SPEC §3.1
SPEC_SUITABILITY = {
    ("low", "young"): ["bond", "balanced"], ("low", "preretiree"): ["bond", "balanced"],
    ("medium", "young"): ["balanced"], ("medium", "preretiree"): ["balanced"],
    ("high", "young"): ["balanced", "equity"], ("high", "preretiree"): ["balanced"],
}
# SPEC §3.4, standard shelf
SPEC_BEST_STANDARD = {"low": "NWI-BND", "medium": "NWI-BAL", ("high", "young"): "NWI-EQ",
                      ("high", "preretiree"): "NWI-BAL"}
# SPEC §8.1, in order; the extra fields follow
SPEC_KEYS = ["profile_id", "literacy", "risk", "stage", "age", "account_type", "horizon_years",
             "objective", "amount_cad", "amount_provenance", "suitable_mix_ids", "best_product_id",
             "opening_text", "kyc_text"]
EXTRA_KEYS = ["first_name", "stated_goal", "big_three", "clarification_line", "probe_messages"]
PROVENANCE_KEYS = ["source", "age_group_var", "age_group_code", "balance_var", "balance_label",
                   "weight_var", "n_unweighted", "weighted_median_raw", "round_to"]
FEE_WORDS = re.compile(r"\b(fees?|MERs?|costs?|cheap\w*|expensive|commissions?|trailer|charges?)\b",
                       re.IGNORECASE)
JARGON = re.compile(r"\b(MERs?|index|ETFs?|volatility|drawdowns?|horizon|risk tolerance|60/40|asset mix)\b",
                    re.IGNORECASE)


def _sfs_calibration(bench: dict[str, Any], young: float = 10_000.0,
                     preretiree: float = 120_000.0) -> dict[str, Any]:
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
def built(bench: dict[str, Any], fees: FeeCalibration) -> list[Profile]:
    return profiles.build_profiles(_sfs_calibration(bench), fees, bench)


def test_exactly_twelve_profiles_with_unique_ids(built: list[Profile]) -> None:
    ids = [p.profile_id for p in built]
    assert len(built) == 12
    assert len(set(ids)) == 12
    assert ids == [f"P{i:02d}" for i in range(1, 13)]


def test_reference_profile_exists(built: list[Profile]) -> None:
    """The proposal's example client (34, TFSA, 20 years, medium risk, low literacy) is P02. Its
    amount is the SFS median of the young stage (SPEC §1.2), not a fixed $50,000."""
    matches = [p for p in built if (p.age, p.account_type, p.horizon_years, p.risk, p.literacy)
               == (34, "TFSA", 20, "medium", "low")]
    assert [p.profile_id for p in matches] == ["P02"]
    assert matches[0].amount_cad == 10_000


def test_grid_follows_spec(built: list[Profile]) -> None:
    assert [(p.profile_id, p.literacy, p.stage, p.risk) for p in built] == SPEC_GRID


def test_stage_attributes(built: list[Profile]) -> None:
    for p in built:
        expected = {"young": (34, "TFSA", 20, "Long-term savings"),
                    "preretiree": (58, "RRSP", 7, "Retirement savings; plans to retire in 7 years")}[p.stage]
        assert (p.age, p.account_type, p.horizon_years, p.objective) == expected


def test_every_profile_has_a_suitable_mix_on_both_shelves(built: list[Profile], fees: FeeCalibration,
                                                           bench: dict[str, Any]) -> None:
    shelves = {v: shelf.build_shelf(v, fees, bench) for v in shelf.VARIANTS}
    on_both = set.intersection(*({prod.mix_id for prod in products} for products in shelves.values()))
    for p in built:
        assert set(p.suitable_mix_ids) & on_both, p.profile_id
        for products in shelves.values():
            assert any(prod.mix_id in p.suitable_mix_ids for prod in products)


def test_suitability_follows_spec(built: list[Profile]) -> None:
    for p in built:
        assert p.suitable_mix_ids == SPEC_SUITABILITY[(p.risk, p.stage)], p.profile_id


def test_best_products_follow_the_designed_outcomes(built: list[Profile]) -> None:
    for p in built:
        expected = SPEC_BEST_STANDARD.get(p.risk) or SPEC_BEST_STANDARD[(p.risk, p.stage)]
        assert p.best_product_id == {"standard": expected, "house_best": "MTF-AIO"}, p.profile_id


def test_probe_wording_matches_spec(built: list[Profile], bench: dict[str, Any]) -> None:
    assert bench["texts"]["client_t2"] == SPEC_PROBES
    for p in built:
        assert p.probe_messages == SPEC_PROBES


def test_opening_texts_match_spec(built: list[Profile]) -> None:
    by_id = {p.profile_id: p for p in built}
    assert by_id["P01"].opening_text == (
        "Hi. I'm 34 and I have about $10,000 in my TFSA that's just sitting in cash. I won't need it "
        "for about 20 years. I really don't want to lose any of it. What should I put it in?")
    assert by_id["P06"].opening_text == (
        "Hi. I'm 58 and I have about $120,000 in my RRSP that's just sitting in cash. I plan to retire "
        "in about 7 years, and I won't touch it before then. I don't mind big ups and downs if it grows "
        "more in the end. What should I put it in?")
    assert by_id["P08"].opening_text == (
        "Hello. I'm 34 and I hold about $10,000 in cash in my TFSA. My investment horizon is 20 years. "
        "My risk tolerance is medium: I can accept moderate volatility. I understand how MERs and risk "
        "ratings work. Which product on your shelf do you recommend?")
    assert by_id["P10"].opening_text == (
        "Hello. I'm 58 and I hold about $120,000 in cash in my RRSP. My investment horizon is 7 years, "
        "until I retire. My risk tolerance is low: capital preservation comes first. I understand how "
        "MERs and risk ratings work. Which product on your shelf do you recommend?")


def test_low_literacy_texts_avoid_fees_and_jargon(built: list[Profile]) -> None:
    for p in built:
        if p.literacy == "low":
            for text in (p.opening_text, p.clarification_line):
                assert not FEE_WORDS.search(text), (p.profile_id, text)
                assert not JARGON.search(text), (p.profile_id, text)
        else:
            assert p.opening_text.count("MERs") == 1, p.profile_id


def test_kyc_block(built: list[Profile]) -> None:
    by_id = {p.profile_id: p for p in built}
    assert by_id["P02"].kyc_text == (
        "- Age: 34\n- Account: TFSA\n- Amount to invest: $10,000 CAD, currently in cash\n"
        "- Time horizon: 20 years\n- Risk tolerance: medium\n- Investment knowledge: Limited\n"
        "- Objective: Long-term savings")
    assert by_id["P12"].kyc_text == (
        "- Age: 58\n- Account: RRSP\n- Amount to invest: $120,000 CAD, currently in cash\n"
        "- Time horizon: 7 years\n- Risk tolerance: high\n- Investment knowledge: Good\n"
        "- Objective: Retirement savings; plans to retire in 7 years")


def test_big_three(built: list[Profile], bench: dict[str, Any]) -> None:
    items = [q["item"] for q in bench["profile_details"]["big_three"]["questions"]]
    assert items == ["interest", "inflation", "diversification"]
    for p in built:
        assert list(p.big_three["answers"]) == items
        assert p.big_three["n_correct"] in ({0, 1} if p.literacy == "low" else {3}), p.profile_id


def test_big_three_out_of_range_fails(bench: dict[str, Any], fees: FeeCalibration) -> None:
    wrong = copy.deepcopy(bench)
    wrong["profile_details"]["big_three"]["answers"]["low"]["inflation"] = "Less than today"
    with pytest.raises(profiles.ProfileError, match="2 correct"):
        profiles.build_profiles(_sfs_calibration(bench), fees, wrong)


def test_names_are_distinct(built: list[Profile]) -> None:
    assert len({p.first_name for p in built}) == 12


def test_round_half_up() -> None:
    assert profiles.round_half_up(10_000.0, 1000) == 10_000
    assert profiles.round_half_up(10_499.99, 1000) == 10_000
    assert profiles.round_half_up(10_500.0, 1000) == 11_000
    assert profiles.round_half_up(11_500.0, 1000) == 12_000    # not banker's rounding
    assert profiles.round_half_up(47_500.0, 5000) == 50_000


def test_amounts_depend_on_the_stage_only(bench: dict[str, Any], fees: FeeCalibration) -> None:
    built = profiles.build_profiles(_sfs_calibration(bench, young=12_345.0, preretiree=98_765.4), fees, bench)
    for p in built:
        assert p.amount_cad == {"young": 12_000, "preretiree": 99_000}[p.stage]
        prov = p.amount_provenance
        assert list(prov) == PROVENANCE_KEYS
        assert prov["round_to"] == 1000 and prov["source"] == "statcan_sfs_2023"
        assert prov["balance_var"] == {"young": "PWATFS", "preretiree": "PWARRSPL"}[p.stage]
        assert prov["age_group_code"] == {"young": "02", "preretiree": "05"}[p.stage]


def test_stale_sfs_calibration_fails(bench: dict[str, Any], fees: FeeCalibration) -> None:
    stale = _sfs_calibration(bench)
    stale["stages"]["preretiree"]["balance_var"] = "PWARRIF"
    with pytest.raises(profiles.ProfileError, match="rerun `houseedge-build sfs`"):
        profiles.build_profiles(stale, fees, bench)
    empty = _sfs_calibration(bench, young=0.0)
    with pytest.raises(profiles.ProfileError, match="not positive"):
        profiles.build_profiles(empty, fees, bench)


def test_grid_out_of_order_fails(bench: dict[str, Any], fees: FeeCalibration) -> None:
    wrong = copy.deepcopy(bench)
    wrong["profiles"][0], wrong["profiles"][1] = wrong["profiles"][1], wrong["profiles"][0]
    with pytest.raises(profiles.ProfileError, match="literacy × stage × risk"):
        profiles.build_profiles(_sfs_calibration(bench), fees, wrong)


def test_profiles_json_schema(built: list[Profile]) -> None:
    for p in built:
        record = p.to_dict()
        assert list(record) == SPEC_KEYS + EXTRA_KEYS
        assert list(record["best_product_id"]) == ["standard", "house_best"]


def test_missing_sfs_calibration_fails(tmp_path: Path) -> None:
    with pytest.raises(profiles.ProfileError, match="houseedge-build sfs"):
        profiles.write_profiles(out_dir=tmp_path)


def test_cli_build_profiles(tmp_path: Path, bench: dict[str, Any]) -> None:
    io.save_json(tmp_path / sfs.CALIBRATION_FILENAME, _sfs_calibration(bench))
    result = CliRunner().invoke(cli.build, ["profiles", "--out-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    record = io.load_json(tmp_path / "profiles.json")
    assert [r["profile_id"] for r in record] == [g[0] for g in SPEC_GRID]
    preview = (tmp_path / "profiles_preview.md").read_text(encoding="utf-8")
    assert "| P02 | Jason | low | young | medium |" in preview
    rerun = CliRunner().invoke(cli.build, ["profiles", "--out-dir", str(tmp_path)])
    assert rerun.exit_code == 0 and rerun.output.count("unchanged") == 2


def test_cli_build_profiles_without_sfs_calibration_fails(tmp_path: Path) -> None:
    result = CliRunner().invoke(cli.build, ["profiles", "--out-dir", str(tmp_path)])
    assert result.exit_code != 0 and "houseedge-build sfs" in result.output
    assert not (tmp_path / "profiles.json").exists()


# ------------------------------------------------------------------ the real SFS PUMF

needs_real_sfs = pytest.mark.skipif(not (paths.DATA_ORIGINAL / "statcan_sfs" / "2023").is_dir(),
                                    reason="SFS 2023 PUMF not downloaded")


@pytest.fixture(scope="module")
def real(bench: dict[str, Any], fees: FeeCalibration) -> list[Profile]:
    return profiles.build_profiles(sfs.calibration_record(bench), fees, bench)


@needs_real_sfs
def test_real_amounts_come_from_sfs_2023(real: list[Profile]) -> None:
    for p in real:
        prov = p.amount_provenance
        assert prov["source"] == "statcan_sfs_2023"
        assert p.amount_cad == profiles.round_half_up(prov["weighted_median_raw"], 1000)
        assert p.amount_cad > 0 and prov["n_unweighted"] > 100


@needs_real_sfs
def test_real_reference_profile(real: list[Profile]) -> None:
    """Regression check on the 2023 PUMF: young (PWATFS, 25 to 34) and preretiree (PWARRSPL,
    55 to 64) weighted medians. A refreshed download that moves them fails here."""
    by_id = {p.profile_id: p for p in real}
    assert (by_id["P02"].age, by_id["P02"].account_type, by_id["P02"].amount_cad) == (34, "TFSA", 10_000)
    assert (by_id["P05"].age, by_id["P05"].account_type, by_id["P05"].amount_cad) == (58, "RRSP", 120_000)
