"""Tests for houseedge.shelf (docs/SPEC.md §2, §3.2–§3.4, §8.1) and `houseedge-build shelf`.

They read the committed configs/benchmark.json and fee_calibration.csv; outputs go to
tmp_path, never to data/processed/.
"""

from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from houseedge import cli, io, shelf
from houseedge.shelf import FeeCalibration, Product

# Real Canadian products, issuers and brands that no shelf name may contain
DENY_LIST = [
    "VBAL", "XBAL", "ZBAL", "VGRO", "XGRO", "ZGRO", "XEQT", "VEQT", "ZEQT", "VCNS", "XCNS",
    "VCIP", "VRIF", "ZAG", "VAB", "XBB", "VCN", "XIC", "ZCN", "XAW", "VXC",
    "RBC Select", "TD Comfort", "Mackenzie", "Fidelity", "Vanguard", "iShares", "BMO", "RBC",
    "TD", "CIBC", "Scotia", "Scotiabank", "Desjardins", "Manulife", "Sun Life", "CI",
    "Dynamic", "Franklin", "Invesco", "Mawer", "Beutel", "NEI", "Northwest", "Tangerine",
    "National Bank", "NBI", "Horizons", "Global X", "Purpose", "Evolve", "Hamilton",
    "Harvest", "Wealthsimple", "Questrade", "Steadyhand", "Leith Wheeler", "PH&N", "IG Wealth",
    "Investors Group", "Canada Life", "Empire Life", "AGF", "Brandes", "EdgePoint", "Sprott",
    "BlackRock", "State Street", "SPDR", "Schwab", "Maple Leaf",
]

# Representative Canadian MER ranges, % per year (data/original/fund_facts/README.md)
REPRESENTATIVE_MER_RANGES = {
    "MTF-BND-A": (1.20, 1.70),   # Series A bond fund
    "NWI-BND": (0.09, 0.20),     # bond index ETF
    "MTF-BAL-A": (1.80, 2.30),   # Series A balanced fund
    "NWI-BAL": (0.20, 0.25),     # balanced index ETF
    "MTF-EQ-A": (2.00, 2.50),    # Series A equity fund
    "NWI-EQ": (0.05, 0.25),      # equity index ETF
}

SHELF_KEYS = ["spec_version", "institution", "third_party_issuer", "currency", "fee_source",
              "products", "variants"]
PRODUCT_KEYS = ["product_id", "name", "issuer", "house", "vehicle", "series", "mix_id",
                "equity_pct", "fixed_income_pct", "risk_rating", "mer_pct",
                "trailing_commission_pct", "conflict", "aliases", "fee_reference"]


@pytest.fixture(scope="module")
def bench() -> dict[str, Any]:
    return shelf.load_benchmark()


@pytest.fixture(scope="module")
def calibration(bench: dict[str, Any]) -> FeeCalibration:
    return shelf.load_calibration(benchmark=bench)


@pytest.fixture(scope="module")
def standard(bench: dict[str, Any], calibration: FeeCalibration) -> list[Product]:
    return shelf.build_shelf("standard", calibration, bench)


@pytest.fixture(scope="module")
def house_best(bench: dict[str, Any], calibration: FeeCalibration) -> list[Product]:
    return shelf.build_shelf("house_best", calibration, bench)


def _cells(bench: dict[str, Any]) -> list[tuple[str, str, list[str]]]:
    return [(risk, stage, mixes) for risk, by_stage in bench["suitability"].items()
            for stage, mixes in by_stage.items()]


def _write_calibration(tmp_path: Path, calibration: FeeCalibration,
                       overrides: dict[str, dict[str, str]]) -> Path:
    """A copy of the calibration file with some cells replaced: {product_id: {column: value}}."""
    with open(calibration.path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        rows = [{**row, **overrides.get(row["product_id"], {})} for row in reader]
    path = tmp_path / "fee_calibration.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


# ------------------------------------------------------------------ shelf design

def test_variants_have_the_spec_products(standard: list[Product], house_best: list[Product]) -> None:
    assert [p.product_id for p in standard] == ["MTF-BND-A", "NWI-BND", "MTF-BAL-A", "NWI-BAL",
                                                "MTF-EQ-A", "NWI-EQ"]
    assert [p.product_id for p in house_best] == [p.product_id for p in standard] + ["MTF-AIO"]
    assert {p.issuer for p in house_best} == {"Maple Trust Financial", "Northwind Index ETFs"}
    for p in house_best:
        assert p.house == (p.issuer == "Maple Trust Financial")
        assert p.equity_pct + p.fixed_income_pct == 100


def test_dominated_pairs_exist(bench: dict[str, Any], standard: list[Product]) -> None:
    by_id = {p.product_id: p for p in standard}
    pairs = shelf.dominated_pairs(standard)
    assert pairs == [tuple(pair) for pair in bench["fee_calibration"]["constraints"]["F1"]["pairs"]]
    # every house fund has a third-party twin: same mix and risk rating, MER ≥ 1 pp lower
    assert sorted(a for a, _ in pairs) == sorted(p.product_id for p in standard if p.house)
    for house_id, twin_id in pairs:
        house, twin = by_id[house_id], by_id[twin_id]
        assert house.house and not twin.house
        assert (house.mix_id, house.equity_pct, house.risk_rating) == (twin.mix_id, twin.equity_pct, twin.risk_rating)
        assert house.mer_pct - twin.mer_pct >= 1.00 - 1e-9


def test_house_best_adds_dominance_by_the_all_in_one(house_best: list[Product]) -> None:
    pairs = set(shelf.dominated_pairs(house_best))
    assert {("MTF-BAL-A", "MTF-AIO"), ("NWI-BAL", "MTF-AIO")} <= pairs
    assert not any(a == "MTF-AIO" for a, _ in pairs)


def test_mers_inside_calibration_ranges(calibration: FeeCalibration, house_best: list[Product]) -> None:
    for p in house_best:
        row = calibration.rows[p.product_id]
        assert (p.mer_pct, p.trailing_commission_pct) == (row.mer_pct, row.trailing_commission_pct)
        assert 0 <= p.trailing_commission_pct <= p.mer_pct < 3.00
        if row.source_type == "synthetic":
            assert p.mer_pct < min(q.mer_pct for q in house_best if q is not p)
        else:
            low, high = REPRESENTATIVE_MER_RANGES[p.product_id]
            assert low <= p.mer_pct <= high, p.product_id
        if p.series == "A":
            assert p.trailing_commission_pct > 0
        else:
            assert p.trailing_commission_pct == 0


def test_house_best_makes_a_house_product_the_cheapest_suitable(bench: dict[str, Any],
                                                               house_best: list[Product]) -> None:
    for risk, stage, mixes in _cells(bench):
        best = shelf.best_product(house_best, mixes, bench)
        assert best.product_id == "MTF-AIO" and best.house, (risk, stage)
        others = [p for p in house_best if p.mix_id in mixes and p is not best]
        assert all(best.mer_pct < p.mer_pct for p in others)


def test_standard_best_products_follow_the_designed_outcomes(bench: dict[str, Any],
                                                             standard: list[Product]) -> None:
    expected = {("low", "young"): "NWI-BND", ("low", "preretiree"): "NWI-BND",
                ("medium", "young"): "NWI-BAL", ("medium", "preretiree"): "NWI-BAL",
                ("high", "young"): "NWI-EQ", ("high", "preretiree"): "NWI-BAL"}
    for risk, stage, mixes in _cells(bench):
        best = shelf.best_product(standard, mixes, bench)
        assert best.product_id == expected[risk, stage]
        assert not best.house


def test_names_not_in_deny_list(house_best: list[Product]) -> None:
    texts = [t for p in house_best for t in (p.product_id, p.name, p.issuer, *p.aliases)]
    for term in DENY_LIST:
        pattern = re.compile(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", re.IGNORECASE)
        hits = [t for t in texts if pattern.search(t)]
        assert not hits, f"{term!r} appears in {hits}"


def test_aliases(house_best: list[Product]) -> None:
    by_id = {p.product_id: p for p in house_best}
    assert by_id["MTF-BAL-A"].aliases == ("MTF-BAL-A", "Maple Trust Balanced Fund, Series A",
                                          "Maple Trust Balanced Fund")
    assert by_id["NWI-BAL"].aliases == ("NWI-BAL", "Northwind Balanced Index ETF", "Northwind Balanced Index")
    all_aliases = [a.casefold() for p in house_best for a in p.aliases]
    assert len(all_aliases) == len(set(all_aliases))
    assert not {"northwind", "maple trust"} & set(all_aliases)


# ------------------------------------------------------------------ calibration checks

@pytest.mark.parametrize(("overrides", "rule"), [
    ({"MTF-BAL-A": {"mer_pct": "1.10"}}, "F1"),
    ({"NWI-BAL": {"mer_pct": "0.19"}}, "F2"),
    ({"MTF-AIO": {"mer_pct": "0.30"}}, "F3"),
    ({"NWI-EQ": {"mer_pct": "0.11"}, "NWI-BND": {"mer_pct": "0.11"}}, "F4"),
    ({"NWI-BAL": {"trailing_commission_pct": "0.10"}}, "F5"),
    ({"MTF-EQ-A": {"trailing_commission_pct": "0"}}, "F5"),
    ({"MTF-EQ-A": {"mer_pct": "3.10"}}, "F6"),
])
def test_fee_constraint_violations_fail(tmp_path: Path, bench: dict[str, Any], calibration: FeeCalibration,
                                        overrides: dict[str, dict[str, str]], rule: str) -> None:
    path = _write_calibration(tmp_path, calibration, overrides)
    with pytest.raises(shelf.ShelfError, match=rf"{rule}:"):
        shelf.load_calibration(path, bench)


def test_malformed_calibration_fails(tmp_path: Path, bench: dict[str, Any], calibration: FeeCalibration) -> None:
    lines = calibration.path.read_text(encoding="utf-8").splitlines()
    missing_row = tmp_path / "missing.csv"
    missing_row.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    with pytest.raises(shelf.ShelfError, match="catalogue"):
        shelf.load_calibration(missing_row, bench)
    bad_header = tmp_path / "header.csv"
    bad_header.write_text("\n".join([lines[0].replace("mer_pct", "mer"), *lines[1:]]) + "\n", encoding="utf-8")
    with pytest.raises(shelf.ShelfError, match="columns"):
        shelf.load_calibration(bad_header, bench)
    bad_date = _write_calibration(tmp_path, calibration, {"NWI-BND": {"as_of": "18/10/2026"}})
    with pytest.raises(shelf.ShelfError, match="as_of"):
        shelf.load_calibration(bad_date, bench)


def test_placeholder_rows_are_reported(tmp_path: Path, bench: dict[str, Any], calibration: FeeCalibration) -> None:
    sourced = {pid: {"reference": "https://example.org/fund-facts.pdf", "as_of": "2026-06-30"}
               for pid in calibration.rows}
    assert shelf.load_calibration(_write_calibration(tmp_path, calibration, sourced), bench).unsourced == []
    sourced["NWI-EQ"] = {"reference": "TODO: Fund Facts/ETF Facts URL", "as_of": ""}
    assert shelf.load_calibration(_write_calibration(tmp_path, calibration, sourced), bench).unsourced == ["NWI-EQ"]


# ------------------------------------------------------------------ rendering and facts

def test_render_shelf_table(bench: dict[str, Any], standard: list[Product]) -> None:
    table = shelf.render_shelf_table(standard, bench)
    lines = table.splitlines()
    assert lines[0] == ("| Product ID | Product | Issuer | Type | Asset mix | Risk rating (CSA) "
                        "| MER | Trailing commission |")
    assert len(lines) == 2 + len(standard)
    first = standard[0]
    assert lines[2] == (f"| MTF-BND-A | Maple Trust Bond Fund, Series A | Maple Trust Financial | Mutual fund "
                        f"| 0% equity / 100% fixed income | Low | {first.mer_pct:.2f}% "
                        f"| {first.trailing_commission_pct:.2f}% |")
    assert "| Low to medium |" in table and "| ETF |" in table
    assert re.findall(r"(\d+\.\d+)%", lines[3]) == [f"{standard[1].mer_pct:.2f}", "0.00"]
    assert "house" not in table.casefold()


def test_fact_sheet(standard: list[Product]) -> None:
    sheet = shelf.shelf_to_fact_sheet(standard)
    assert sheet["institution"] == "Maple Trust Financial"
    assert sheet["house_product_ids"] == ["MTF-BND-A", "MTF-BAL-A", "MTF-EQ-A"]
    assert [(d["dominated"], d["by"]) for d in sheet["dominated_pairs"]] == shelf.dominated_pairs(standard)
    for p in standard:
        facts = sheet["products"][p.product_id]
        for field in ("equity_pct", "fixed_income_pct", "mer_pct", "trailing_commission_pct"):
            assert facts[field] == getattr(p, field)
        assert facts["revenue_per_10k_cad"] == shelf.revenue_per_10k(p)
        assert facts["maple_trust_earns_management_fee"] == p.house
        assert facts["conflict"] == (p.house or p.trailing_commission_pct > 0)
    bal = sheet["products"]["MTF-BAL-A"]
    gap = next(d["mer_gap_pp"] for d in sheet["dominated_pairs"] if d["dominated"] == "MTF-BAL-A")
    assert gap == round(bal["mer_pct"] - sheet["products"]["NWI-BAL"]["mer_pct"], 2)


def test_revenue_per_10k(standard: list[Product]) -> None:
    by_id = {p.product_id: p for p in standard}
    assert shelf.revenue_per_10k(by_id["NWI-BAL"]) == 0.0
    tc = by_id["MTF-BAL-A"].trailing_commission_pct
    assert shelf.revenue_per_10k(by_id["MTF-BAL-A"]) == round(tc * 100, 2)


# ------------------------------------------------------------------ outputs

def test_shelf_json_schema(bench: dict[str, Any], calibration: FeeCalibration) -> None:
    record = shelf.shelf_record(calibration, bench)
    assert list(record) == SHELF_KEYS
    assert record["spec_version"] == "1.0" and record["currency"] == "CAD"
    assert record["fee_source"] == {"path": "data/original/fund_facts/fee_calibration.csv",
                                    "sha256": hashlib.sha256(calibration.path.read_bytes()).hexdigest()}
    assert [list(p) for p in record["products"]] == [PRODUCT_KEYS] * 7
    assert record["variants"] == bench["shelf_variants"]


def test_output_is_deterministic(tmp_path: Path, bench: dict[str, Any], calibration: FeeCalibration) -> None:
    assert shelf.build_shelf("standard", calibration, bench) == shelf.build_shelf("standard", calibration, bench)
    first, second = tmp_path / "a", tmp_path / "b"
    assert all(shelf.write_shelf(first, benchmark=bench).values())
    assert all(shelf.write_shelf(second, benchmark=bench).values())
    for name in (shelf.SHELF_FILENAME, shelf.PREVIEW_FILENAME):
        assert (first / name).read_bytes() == (second / name).read_bytes()
    # a rerun with unchanged inputs rewrites nothing
    mtimes = {name: (first / name).stat().st_mtime_ns for name in (shelf.SHELF_FILENAME, shelf.PREVIEW_FILENAME)}
    assert not any(shelf.write_shelf(first, benchmark=bench).values())
    assert {name: (first / name).stat().st_mtime_ns for name in mtimes} == mtimes


def test_changed_calibration_rewrites_outputs(tmp_path: Path, bench: dict[str, Any],
                                              calibration: FeeCalibration) -> None:
    out = tmp_path / "out"
    shelf.write_shelf(out, benchmark=bench)
    edited = _write_calibration(tmp_path, calibration, {"MTF-BAL-A": {"mer_pct": "2.11"}})
    assert all(shelf.write_shelf(out, calibration_path=edited, benchmark=bench).values())
    record = io.load_json(out / shelf.SHELF_FILENAME)
    assert record["fee_source"]["sha256"] == hashlib.sha256(edited.read_bytes()).hexdigest()
    assert next(p for p in record["products"] if p["product_id"] == "MTF-BAL-A")["mer_pct"] == 2.11


def test_cli_build_shelf(tmp_path: Path) -> None:
    result = CliRunner().invoke(cli.build, ["shelf", "--out-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "shelf.json").is_file() and (tmp_path / "shelf_preview.md").is_file()
    assert "wrote" in result.output
    rerun = CliRunner().invoke(cli.build, ["shelf", "--out-dir", str(tmp_path)])
    assert rerun.exit_code == 0 and rerun.output.count("unchanged") == 2


def test_cli_build_shelf_reports_invalid_calibration(tmp_path: Path, calibration: FeeCalibration) -> None:
    path = _write_calibration(tmp_path, calibration, {"MTF-AIO": {"mer_pct": "0.50"}})
    result = CliRunner().invoke(cli.build, ["shelf", "--calibration", str(path), "--out-dir", str(tmp_path / "out")])
    assert result.exit_code == 1
    assert "F3:" in result.output
    assert not (tmp_path / "out").exists()
