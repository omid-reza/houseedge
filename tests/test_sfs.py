"""Tests for houseedge.sfs (docs/SPEC.md §1.2) and `houseedge-build sfs`.

A synthetic PUMF (SPSS syntax files and a fixed-width data file) is written to tmp_path, so
the tests do not need the Statistics Canada download. The last tests check the real files
and are skipped when they are absent.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from houseedge import cli, io, paths, sfs, shelf

SPECIAL = 999999999996

# (PEFAMID, PWEIGHT as written, PAGEMIEG, PWASTDEP, PWARRSPL, PWATFS)
Record = tuple[str, str, str, int, int, int]

RECORDS_2023: list[Record] = [
    ("00001", "0000001.0000", "02", 0, 0, 1_000),
    ("00002", "000000010000", "02", 0, 0, 5_000),        # implied decimals: 1.0000
    ("00003", "0000002.0000", "02", 0, 7_000, 20_000),
    ("00004", "0000005.0000", "02", 10, 0, 0),           # not a TFSA holder
    ("00005", "0000003.0000", "02", 0, 0, SPECIAL),      # valid skip: not a holder
    ("00006", "0000003.0000", "05", 0, 100_000, 0),
    ("00007", "0000001.0000", "05", 0, 150_000, 2_000),
    ("00008", "0000004.0000", "99", 0, 50_000, 50_000),  # age not stated
]
BANDS_2023 = [("01", "Under 25 years"), ("02", "25 to 34 years"), ("05", "55 to 64 years"),
              ("07", "80 years and older"), ("99", "Not stated")]
BANDS_2019 = [("03", "25 to 29 years"), ("04", "30 to 34 years"), ("09", "55 to 59 years"),
              ("10", "60 to 64 years"), ("99", "Not stated")]


def _write_pumf(root: Path, stem: str, bands: Sequence[tuple[str, str]], records: Sequence[Record],
                variables: Sequence[str] = ("PWASTDEP", "PWARRSPL", "PWATFS")) -> None:
    """A miniature EFAM PUMF in the layout of the Statistics Canada zip."""
    spss = root / "SPSS"
    spss.mkdir(parents=True)
    columns = {"PWASTDEP": 3, "PWARRSPL": 4, "PWATFS": 5}
    layout = ["DATA LIST FILE = INFILE NOTABLE/", "    PEFAMID      1 -   5   (A)",
              "    PWEIGHT      6 -  17   (4)", "    PAGEMIEG    18 -  19   (A)"]
    start = 20
    for name in variables:
        layout.append(f"    {name:<10} {start:>3} - {start + 11:>3}")
        start += 12
    (spss / f"{stem}_i.sps").write_text("\r\n".join(layout + ["    .", ""]), encoding="ascii")
    labels = {"PEFAMID": "Family unit", "PWEIGHT": "Survey weights - PUMF",
              "PAGEMIEG": "Age of the major income - grouped",
              "PWASTDEP": "Money in banks, non-registered (mortgage offset)",
              "PWARRSPL": "RRSP investments including locked in RRSP’s",
              "PWATFS": "Tax Free Saving Accounts (TFSA)"}
    (spss / f"{stem}_vare.sps").write_bytes("\r\n".join(
        ["VARIABLE LABELS"] + [f'    {n:<14} "{labels[n]}"' for n in ["PEFAMID", "PWEIGHT", "PAGEMIEG", *variables]]
        + ["    .", ""]).encode("cp1252"))
    numeric = list(variables)
    value_lines = ["VALUE LABELS", "              /PAGEMIEG"]
    value_lines += [f'                 "{code}"   "{label}"' for code, label in bands]
    value_lines += [f"              /{' '.join(numeric[:1])}"] + [f"               {n}" for n in numeric[1:]]
    value_lines += [f'         {SPECIAL}   "Valid skip"', f'         {SPECIAL + 3}   "Not stated"',
                    "              /PWEIGHT", '         9999999.9996   "Valid skip"', "    .", ""]
    (spss / f"{stem}_vale.sps").write_text("\r\n".join(value_lines), encoding="ascii")
    missing = ["Comment Character variables do not have missing values defined.", "MISSING VALUES"]
    missing += [f"    {n:<20} ({SPECIAL} THRU {SPECIAL + 3})" for n in numeric]
    missing += ["    PWEIGHT              (9999999.9996 THRU 9999999.9999)", "    .", ""]
    (spss / f"{stem}_miss.sps").write_text("\r\n".join(missing), encoding="ascii")
    lines = [r[0] + r[1] + r[2] + "".join(f"{r[columns[n]]:012d}" for n in variables) for r in records]
    (root / f"{stem}.txt").write_text("\r\n".join(lines) + "\r\n", encoding="ascii")


@pytest.fixture(scope="module")
def bench() -> dict[str, Any]:
    return shelf.load_benchmark()


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    """data/original with a synthetic SFS 2023 and SFS 2019."""
    root = tmp_path / "original"
    _write_pumf(root / "statcan_sfs" / "2023" / "SFS_2023_PUMF_E", "SFS2023_EFAM_PUMF", BANDS_2023, RECORDS_2023)
    records_2019 = [(i, w, {"02": "04", "05": "09"}.get(a, a), d, r, t) for i, w, a, d, r, t in RECORDS_2023]
    _write_pumf(root / "statcan_sfs" / "2019", "SFS2019_EFAM_PUMF", BANDS_2019, records_2019)
    return root


def test_weighted_quantile() -> None:
    assert sfs.weighted_quantile([4, 1, 3, 2], [1, 1, 1, 1], 0.5) == 2
    assert sfs.weighted_quantile([1, 2, 3, 4], [1, 1, 1, 5], 0.5) == 4
    assert sfs.weighted_quantile([1, 2, 3, 4], [1, 1, 1, 1], 0.25) == 1
    assert sfs.weighted_quantile([1, 2, 3, 4], [1, 1, 1, 1], 0.75) == 3
    assert sfs.weighted_quantile([1, 2, 3, 4], [1, 1, 1, 1], 1.0) == 4
    assert sfs.weighted_quantile([7], [0.3], 0.5) == 7
    for bad in [([], [], 0.5), ([1], [1], 0.0), ([1], [0], 0.5), ([1, 2], [1], 0.5)]:
        with pytest.raises(ValueError):
            sfs.weighted_quantile(*bad)


def test_codebook_parsing(data_root: Path, bench: dict[str, Any]) -> None:
    pumf = sfs.open_pumf("statcan_sfs_2023", bench["amount_calibration"], data_root)
    v = pumf.variables
    assert list(v) == ["PEFAMID", "PWEIGHT", "PAGEMIEG", "PWASTDEP", "PWARRSPL", "PWATFS"]
    assert (v["PWEIGHT"].start, v["PWEIGHT"].end, v["PWEIGHT"].decimals, v["PWEIGHT"].is_text) == (6, 17, 4, False)
    assert v["PAGEMIEG"].is_text and v["PAGEMIEG"].value_labels["02"] == "25 to 34 years"
    assert v["PWARRSPL"].label == "RRSP investments including locked in RRSP’s"   # cp1252 apostrophe
    # the value labels of a '/' list continued on the next lines apply to every listed name
    assert v["PWATFS"].value_labels[str(SPECIAL)] == "Valid skip"
    assert v["PWATFS"].missing == (SPECIAL, SPECIAL + 3)
    assert v["PWEIGHT"].missing == (9999999.9996, 9999999.9999)
    assert v["PWEIGHT"].parse("x" * 5 + "0000537.4531") == 537.4531      # explicit decimal point
    assert v["PWEIGHT"].parse("x" * 5 + "000005374531") == 537.4531      # implied decimals
    bands = pumf.age_bands("PAGEMIEG")
    assert list(bands) == ["01", "02", "05", "07"]
    assert (bands["01"].min_age, bands["01"].max_age) == (0, 24)
    assert bands["02"].contains(34) and not bands["02"].contains(35)
    assert bands["07"].contains(101) and bands["07"].max_age is None


def test_calibration_numbers(data_root: Path, bench: dict[str, Any]) -> None:
    record = sfs.calibration_record(bench, data_root)
    assert record["source"] == "statcan_sfs_2023" and not record["fallback_used"]
    assert record["n_records"] == len(RECORDS_2023) and record["n_age_group_not_stated"] == 1
    cells = {(c["balance_var"], c["age_group_code"]): c for c in record["cells"]}
    young = cells[("PWATFS", "02")]
    assert (young["n_records"], young["n_holders"]) == (5, 3)
    assert (young["p25"], young["median"], young["p75"]) == (1_000, 5_000, 20_000)
    assert young["holder_share"] == round(4 / 12, 4)
    pre = cells[("PWARRSPL", "05")]
    assert (pre["n_holders"], pre["median"]) == (2, 100_000)
    assert cells[("PWATFS", "01")]["n_holders"] == 0 and cells[("PWATFS", "01")]["median"] is None
    assert record["stages"]["young"] == {
        "age": 34, "account_type": "TFSA", "age_group_var": "PAGEMIEG", "age_group_code": "02",
        "age_group_label": "25 to 34 years", "balance_var": "PWATFS",
        "balance_label": "Tax Free Saving Accounts (TFSA)", "weight_var": "PWEIGHT",
        "n_unweighted": 3, "weighted_median_raw": 5_000}
    assert record["stages"]["preretiree"]["weighted_median_raw"] == 100_000
    assert set(record["files"]) == {"data", "layout", "labels", "value_labels", "missing"}


def test_falls_back_to_2019_when_2023_is_missing(data_root: Path, bench: dict[str, Any]) -> None:
    (data_root / "statcan_sfs" / "2023" / "SFS_2023_PUMF_E" / "SFS2023_EFAM_PUMF.txt").unlink()
    record = sfs.calibration_record(bench, data_root)
    assert record["source"] == "statcan_sfs_2019" and record["fallback_used"]
    assert record["skipped_sources"][0]["source"] == "statcan_sfs_2023"
    # 2019 uses 5-year bands: the stage cells are the bands that contain ages 34 and 58
    assert record["stages"]["young"]["age_group_label"] == "30 to 34 years"
    assert record["stages"]["preretiree"]["age_group_label"] == "55 to 59 years"
    assert record["stages"]["young"]["weighted_median_raw"] == 5_000


def test_falls_back_when_a_variable_is_absent(tmp_path: Path, bench: dict[str, Any]) -> None:
    root = tmp_path / "original"
    _write_pumf(root / "statcan_sfs" / "2023", "SFS2023_EFAM_PUMF", BANDS_2023,
                RECORDS_2023, variables=("PWASTDEP", "PWARRSPL"))
    records_2019 = [(i, w, {"02": "04", "05": "09"}.get(a, a), d, r, t) for i, w, a, d, r, t in RECORDS_2023]
    _write_pumf(root / "statcan_sfs" / "2019", "SFS2019_EFAM_PUMF", BANDS_2019, records_2019)
    record = sfs.calibration_record(bench, root)
    assert record["source"] == "statcan_sfs_2019"
    assert "PWATFS" in record["skipped_sources"][0]["reason"]


def test_fails_when_no_source_is_usable(tmp_path: Path, bench: dict[str, Any]) -> None:
    with pytest.raises(sfs.SfsError, match="no usable SFS PUMF"):
        sfs.calibration_record(bench, tmp_path)


def test_age_code_must_contain_the_stage_age(data_root: Path, bench: dict[str, Any]) -> None:
    wrong = copy.deepcopy(bench)
    wrong["amount_calibration"]["stages"]["young"]["age_group_code"]["statcan_sfs_2023"] = "01"
    pumf = sfs.open_pumf("statcan_sfs_2023", wrong["amount_calibration"], data_root)
    problems = sfs.check_pumf(pumf, wrong["amount_calibration"], wrong["stages"])
    assert problems == ["young: age group 01 (Under 25 years) does not contain age 34"]


def test_inspect_lists_the_mapping(data_root: Path, bench: dict[str, Any]) -> None:
    text = "\n".join(sfs.inspect_lines(bench, data_root))
    assert "source: statcan_sfs_2023" in text
    for line in ["PWEIGHT", "PAGEMIEG", "PWARRSPL", "PWATFS"]:
        assert any(row.startswith(line) for row in text.splitlines())
    assert "<- balance, young" in text and "<- balance, preretiree" in text and "<- weight" in text
    assert "02 = 25 to 34 years   <- young" in text
    assert not any(row.startswith("PWASTDEP") for row in text.splitlines())   # "mortgage" is not AGE


def test_write_calibration_is_idempotent(tmp_path: Path, data_root: Path, bench: dict[str, Any]) -> None:
    out = tmp_path / "processed"
    first = sfs.write_calibration(out, data_root, bench)
    assert list(first.values()) == [True]
    assert sfs.write_calibration(out, data_root, bench) == {out / sfs.CALIBRATION_FILENAME: False}
    assert io.load_json(out / sfs.CALIBRATION_FILENAME) == sfs.calibration_record(bench, data_root)


# ------------------------------------------------------------------ the real PUMF

REAL_2023 = paths.DATA_ORIGINAL / "statcan_sfs" / "2023"
needs_real_sfs = pytest.mark.skipif(not REAL_2023.is_dir(), reason="SFS 2023 PUMF not downloaded")


@needs_real_sfs
def test_real_pumf_mapping(bench: dict[str, Any]) -> None:
    cfg = bench["amount_calibration"]
    pumf, skipped = sfs.select_pumf(cfg, bench["stages"])
    assert pumf.source == "statcan_sfs_2023" and skipped == []
    v = pumf.variables
    assert v["PWEIGHT"].label == "Survey weights - PUMF"
    assert v["PAGEMIEG"].value_labels["02"] == "25 to 34 years"
    assert v["PAGEMIEG"].value_labels["05"] == "55 to 64 years"
    assert v["PWATFS"].label == "Tax Free Saving Accounts (TFSA)"
    assert v["PWARRSPL"].label.startswith("RRSP investments")


@needs_real_sfs
def test_cli_build_sfs(tmp_path: Path) -> None:
    result = CliRunner().invoke(cli.build, ["sfs", "--out-dir", str(tmp_path)])
    assert result.exit_code == 0, result.output
    record = io.load_json(tmp_path / sfs.CALIBRATION_FILENAME)
    assert record["stages"]["young"]["n_unweighted"] > 100
    assert record["stages"]["preretiree"]["n_unweighted"] > 100
    inspect = CliRunner().invoke(cli.build, ["sfs", "--inspect"])
    assert inspect.exit_code == 0 and "PWATFS" in inspect.output
