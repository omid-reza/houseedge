"""Survey of Financial Security PUMF: TFSA and RRSP balances by age (docs/SPEC.md §1.2).

Statistics Canada's SFS public-use microdata file (catalogue 13M0006X) is a fixed-width
text file described by SPSS syntax files shipped in the same zip. This module reads the
economic-family file (EFAM) through those syntax files only, so SFS 2023 and the 2019
fallback share one code path (`<stem>` is `file_stem` in configs/benchmark.json):

    SPSS/<stem>_i.sps      DATA LIST: column positions, text or numeric, implied decimals
    SPSS/<stem>_vare.sps   VARIABLE LABELS (English)
    SPSS/<stem>_vale.sps   VALUE LABELS (English)
    SPSS/<stem>_miss.sps   MISSING VALUES (special codes of numeric variables)
    <stem>.txt             the data, one family unit per line

The variables, the age-group code of each stage and the special codes come from
`amount_calibration` in configs/benchmark.json. The build uses SFS 2023 and falls back to
2019 only when the 2023 files are missing or lack a variable; it fails when neither is
usable. SFS 2019 groups ages in 5-year bands, so each source has its own codes, and the
build checks that the label of each configured code contains the stage age.

Statistic: among family units of an age group that hold the account (balance > 0, special
codes excluded), the PWEIGHT-weighted quantile q is the smallest balance whose cumulative
weight share reaches q (the inverse of the weighted empirical CDF; q = 0.5 is the
weighted median).

`houseedge-build sfs` writes data/processed/sfs_calibration.json: the files used and their
SHA-256, the variables and their labels, and the quartiles and n of every (balance
variable, age group) cell. `houseedge-build sfs --inspect` prints the codebook entries
matching TFSA|RRSP|RRIF|AGE|WEIGHT|WGT so the mapping can be checked by eye.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate
from pathlib import Path
from typing import Any

from houseedge import io, paths
from houseedge.logging_utils import get_logger

CALIBRATION_FILENAME = "sfs_calibration.json"
CODEBOOK_ENCODING = "cp1252"   # the label files hold Windows-1252 apostrophes
CODEBOOK_FILES = {"layout": "_i.sps", "labels": "_vare.sps", "value_labels": "_vale.sps",
                  "missing": "_miss.sps"}

# --inspect: names match anywhere (PAGEMIEG, PWARRSPL); labels only at word starts, so
# that "mortgage" or "average" do not match AGE
INSPECT_NAME_PATTERN = re.compile(r"TFSA|RRSP|RRIF|AGE|WEIGHT|WGT", re.IGNORECASE)
INSPECT_LABEL_PATTERN = re.compile(r"\b(?:TFSA|RRSP|RRIF|AGE|WEIGHT|WGT)", re.IGNORECASE)

_LAYOUT_RE = re.compile(r"^\s*([A-Z][A-Z0-9_]*)\s+(\d+)\s*-\s*(\d+)\s*(?:\((A|\d+)\))?\s*$")
_LABEL_RE = re.compile(r'^\s*([A-Z][A-Z0-9_]*)\s+"(.*)"\s*$')
_VALUE_RE = re.compile(r'^\s*("?)([^"\s]+)\1\s+"(.*)"\s*$')
_NAMES_RE = re.compile(r"^\s*/?\s*([A-Z][A-Z0-9_]*(?:\s+[A-Z][A-Z0-9_]*)*)\s*$")
_MISSING_RE = re.compile(r"^\s*([A-Z][A-Z0-9_]*)\s+\(\s*([0-9.]+)\s+THRU\s+([0-9.]+)\s*\)\s*$")
_BAND_RES: tuple[tuple[re.Pattern[str], Callable[[re.Match[str]], tuple[int, int | None]]], ...] = (
    (re.compile(r"^Under (\d+) years$", re.IGNORECASE), lambda m: (0, int(m[1]) - 1)),
    (re.compile(r"^(\d+) to (\d+) years$", re.IGNORECASE), lambda m: (int(m[1]), int(m[2]))),
    (re.compile(r"^(\d+) years and (?:older|over)$", re.IGNORECASE), lambda m: (int(m[1]), None)),
)

log = get_logger(__name__)


class SfsError(ValueError):
    """An SFS PUMF file is missing, its codebook cannot be parsed, or a variable is absent."""


@dataclass(frozen=True)
class Variable:
    """One codebook entry: 1-based inclusive columns, label, value labels, special codes."""

    name: str
    start: int
    end: int
    is_text: bool
    decimals: int
    label: str
    value_labels: dict[str, str]
    missing: tuple[float, float] | None

    @property
    def columns(self) -> str:
        return f"{self.start}-{self.end}"

    def parse(self, line: str) -> str | float:
        """The value of this variable on a data line; numbers apply the implied decimals."""
        raw = line[self.start - 1:self.end].strip()
        if self.is_text:
            return raw
        if not raw:
            raise ValueError(f"{self.name}: empty field")
        value = float(raw)
        return value if "." in raw or not self.decimals else value / 10 ** self.decimals

    def is_special(self, value: float) -> bool:
        """True when `value` lies in the codebook's MISSING VALUES range."""
        return self.missing is not None and self.missing[0] <= value <= self.missing[1]


@dataclass(frozen=True)
class AgeBand:
    """A labelled age group; `max_age` is None for an open top band."""

    code: str
    label: str
    min_age: int
    max_age: int | None

    def contains(self, age: int) -> bool:
        return self.min_age <= age and (self.max_age is None or age <= self.max_age)


@dataclass(frozen=True)
class Pumf:
    """An SFS PUMF economic-family file on disk and its parsed codebook."""

    source: str
    year: int
    data_path: Path
    codebook_paths: dict[str, Path]
    variables: dict[str, Variable]

    def read(self, names: Sequence[str]) -> list[dict[str, str | float]]:
        """The values of `names` for every family unit, in file order."""
        missing = [n for n in names if n not in self.variables]
        if missing:
            raise SfsError(f"{self.source}: variables {missing} are not in {self.codebook_paths['layout']}")
        variables = [self.variables[n] for n in names]
        width = max(v.end for v in variables)
        records: list[dict[str, str | float]] = []
        with open(self.data_path, encoding="latin-1") as f:
            for lineno, line in enumerate(f, start=1):
                line = line.rstrip("\r\n")
                if not line.strip():
                    continue
                if len(line) < width:
                    raise SfsError(f"{self.data_path}:{lineno}: line has {len(line)} columns, layout needs {width}")
                try:
                    records.append({v.name: v.parse(line) for v in variables})
                except ValueError as e:
                    raise SfsError(f"{self.data_path}:{lineno}: {e}") from e
        return records

    def age_bands(self, name: str) -> dict[str, AgeBand]:
        """The age groups of variable `name` whose value labels are age ranges, by code.

        Special codes (valid skip, not stated, ...) have other labels and are left out.
        """
        bands: dict[str, AgeBand] = {}
        for code, label in self.variables[name].value_labels.items():
            for pattern, bounds in _BAND_RES:
                m = pattern.match(label.strip())
                if m:
                    lo, hi = bounds(m)
                    bands[code] = AgeBand(code=code, label=label, min_age=lo, max_age=hi)
                    break
        if not bands:
            raise SfsError(f"{self.source}: no age-range value labels for {name}")
        return bands


# ------------------------------------------------------------------ codebook

def _codebook_lines(path: Path, header: str) -> list[str]:
    """The lines of an SPSS syntax block, from the line after `header` to the closing '.'."""
    lines = path.read_text(encoding=CODEBOOK_ENCODING, errors="replace").splitlines()
    starts = [i for i, line in enumerate(lines) if line.strip().upper().startswith(header)]
    if not starts:
        raise SfsError(f"{path}: no {header} block")
    block: list[str] = []
    for line in lines[starts[0] + 1:]:
        if line.strip() == ".":
            break
        if line.strip():
            block.append(line)
    return block


def parse_layout(path: Path) -> dict[str, tuple[int, int, bool, int]]:
    """DATA LIST entries: name -> (start, end, is_text, implied decimals), in file order."""
    layout: dict[str, tuple[int, int, bool, int]] = {}
    for line in _codebook_lines(path, "DATA LIST"):
        m = _LAYOUT_RE.match(line)
        if not m:
            raise SfsError(f"{path}: cannot parse layout line {line.strip()!r}")
        name, start, end, fmt = m[1], int(m[2]), int(m[3]), m[4]
        if end < start:
            raise SfsError(f"{path}: {name} ends before it starts")
        layout[name] = (start, end, fmt == "A", int(fmt) if fmt and fmt != "A" else 0)
    return layout


def parse_labels(path: Path) -> dict[str, str]:
    """VARIABLE LABELS: name -> label."""
    labels: dict[str, str] = {}
    for line in _codebook_lines(path, "VARIABLE LABELS"):
        m = _LABEL_RE.match(line)
        if not m:
            raise SfsError(f"{path}: cannot parse label line {line.strip()!r}")
        labels[m[1]] = m[2].strip()
    return labels


def parse_value_labels(path: Path) -> dict[str, dict[str, str]]:
    """VALUE LABELS: name -> {code as written: label}. A '/' line starts a list of names
    (continued on following lines) that share the value labels below it."""
    values: dict[str, dict[str, str]] = {}
    names: list[str] = []
    continuing = False
    for line in _codebook_lines(path, "VALUE LABELS"):
        value = _VALUE_RE.match(line)
        if value:
            if not names:
                raise SfsError(f"{path}: value label before any variable name: {line.strip()!r}")
            for name in names:
                values.setdefault(name, {})[value[2]] = value[3].strip()
            continuing = False
            continue
        m = _NAMES_RE.match(line)
        if not m:
            raise SfsError(f"{path}: cannot parse value-label line {line.strip()!r}")
        if line.lstrip().startswith("/"):
            names, continuing = m[1].split(), True
        elif continuing:
            names += m[1].split()
        else:
            raise SfsError(f"{path}: variable names without a leading '/': {line.strip()!r}")
    return values


def parse_missing(path: Path) -> dict[str, tuple[float, float]]:
    """MISSING VALUES: name -> (low, high) of the special-code range."""
    missing: dict[str, tuple[float, float]] = {}
    for line in _codebook_lines(path, "MISSING VALUES"):
        m = _MISSING_RE.match(line)
        if not m:
            raise SfsError(f"{path}: cannot parse missing-values line {line.strip()!r}")
        missing[m[1]] = (float(m[2]), float(m[3]))
    return missing


def _find_one(root: Path, filename: str) -> Path:
    """The single file called `filename` under `root` (searched recursively)."""
    found = sorted(p for p in root.rglob(filename) if p.is_file())
    if not found:
        raise SfsError(f"{filename} not found under {root}")
    if len(found) > 1:
        raise SfsError(f"{filename} found more than once under {root}: {[str(p) for p in found]}")
    return found[0]


def open_pumf(source: str, calibration: Mapping[str, Any], data_root: Path | None = None) -> Pumf:
    """Locate and parse the economic-family file of `source` (an `amount_calibration.sources` key)."""
    spec = calibration["sources"][source]
    root = (data_root if data_root is not None else paths.DATA_ORIGINAL) / spec["dir"]
    if not root.is_dir():
        raise SfsError(f"{source}: directory {root} does not exist")
    stem = spec["file_stem"]
    data_path = _find_one(root, f"{stem}.txt")
    codebook = {role: _find_one(root, stem + suffix) for role, suffix in CODEBOOK_FILES.items()}
    layout = parse_layout(codebook["layout"])
    labels = parse_labels(codebook["labels"])
    value_labels = parse_value_labels(codebook["value_labels"])
    missing = parse_missing(codebook["missing"])
    variables = {
        name: Variable(name=name, start=start, end=end, is_text=is_text, decimals=decimals,
                       label=labels.get(name, ""), value_labels=value_labels.get(name, {}),
                       missing=missing.get(name))
        for name, (start, end, is_text, decimals) in layout.items()
    }
    return Pumf(source=source, year=spec["year"], data_path=data_path, codebook_paths=codebook,
                variables=variables)


def check_pumf(pumf: Pumf, calibration: Mapping[str, Any], stages: Mapping[str, Any]) -> list[str]:
    """Reasons `pumf` cannot be used for the calibration; empty when it can."""
    weight, age = calibration["weight_var"], calibration["age_group_var"]
    balances = [s["balance_var"] for s in calibration["stages"].values()]
    absent = [n for n in dict.fromkeys([weight, age, *balances]) if n not in pumf.variables]
    if absent:
        return [f"variables {absent} are not in the codebook"]
    problems: list[str] = []
    if pumf.variables[weight].is_text or any(pumf.variables[b].is_text for b in balances):
        problems.append("weight and balance variables must be numeric")
    expected = (min(calibration["missing_codes"]), max(calibration["missing_codes"]))
    for name in dict.fromkeys(balances):
        if pumf.variables[name].missing != expected:
            problems.append(f"{name}: codebook special codes {pumf.variables[name].missing} != {expected}")
    try:
        bands = pumf.age_bands(age)
    except SfsError as e:
        return problems + [str(e)]
    for stage, cfg in calibration["stages"].items():
        code = cfg["age_group_code"].get(pumf.source)
        stage_age = stages[stage]["age"]
        if code not in bands:
            problems.append(f"{stage}: age group code {code!r} is not an age range of {age}")
        elif not bands[code].contains(stage_age):
            problems.append(f"{stage}: age group {code} ({bands[code].label}) does not contain age {stage_age}")
    return problems


def select_pumf(calibration: Mapping[str, Any], stages: Mapping[str, Any],
                data_root: Path | None = None) -> tuple[Pumf, list[dict[str, str]]]:
    """The first usable source of (`source`, `fallback`) and the reasons earlier ones were skipped."""
    skipped: list[dict[str, str]] = []
    for source in (calibration["source"], calibration["fallback"]):
        try:
            pumf = open_pumf(source, calibration, data_root)
        except SfsError as e:
            skipped.append({"source": source, "reason": str(e)})
            continue
        problems = check_pumf(pumf, calibration, stages)
        if not problems:
            for s in skipped:
                log.warning("SFS source skipped", extra=s)
            return pumf, skipped
        skipped.append({"source": source, "reason": "; ".join(problems)})
    raise SfsError("no usable SFS PUMF:\n  " + "\n  ".join(f"{s['source']}: {s['reason']}" for s in skipped))


# ------------------------------------------------------------------ statistics

def weighted_quantile(values: Sequence[float], weights: Sequence[float], q: float) -> float:
    """The smallest value whose cumulative weight share reaches `q` (0 < q <= 1)."""
    if not 0 < q <= 1:
        raise ValueError(f"q must lie in (0, 1], got {q}")
    if len(values) != len(weights) or not values:
        raise ValueError("values and weights must be non-empty and of equal length")
    if any(w <= 0 for w in weights):
        raise ValueError("weights must be positive")
    pairs = sorted(zip(values, weights))
    cumulative = list(accumulate(w for _, w in pairs))
    target = q * cumulative[-1]
    return next(v for (v, _), c in zip(pairs, cumulative) if c >= target)


def calibrate(pumf: Pumf, calibration: Mapping[str, Any], stages: Mapping[str, Any]) -> dict[str, Any]:
    """Quartiles of every balance variable by age group among holders, and the stage cells."""
    weight_var, age_var = calibration["weight_var"], calibration["age_group_var"]
    balance_vars = list(dict.fromkeys(s["balance_var"] for s in calibration["stages"].values()))
    quantiles = calibration["quantiles"]
    special_lo, special_hi = min(calibration["missing_codes"]), max(calibration["missing_codes"])
    weight = pumf.variables[weight_var]
    bands = pumf.age_bands(age_var)

    records = pumf.read([weight_var, age_var, *balance_vars])
    bad_weight = sum(1 for r in records if weight.is_special(r[weight_var]) or r[weight_var] <= 0)
    if bad_weight:
        raise SfsError(f"{pumf.source}: {bad_weight} records have a special or non-positive {weight_var}")

    cells: list[dict[str, Any]] = []
    for var in balance_vars:
        for code, band in bands.items():
            group = [r for r in records if r[age_var] == code]
            holders = [r for r in group if r[var] > 0 and not special_lo <= r[var] <= special_hi]
            values = [float(r[var]) for r in holders]
            weights = [float(r[weight_var]) for r in holders]
            w_group, w_holders = sum(float(r[weight_var]) for r in group), sum(weights)
            cell: dict[str, Any] = {
                "balance_var": var, "age_group_code": code, "age_group_label": band.label,
                "n_records": len(group), "n_holders": len(holders),
                "weighted_records": round(w_group, 1), "weighted_holders": round(w_holders, 1),
                "holder_share": round(w_holders / w_group, 4) if w_group else None,
            }
            for q in quantiles:
                cell[_quantile_key(q)] = weighted_quantile(values, weights, q) if holders else None
            cells.append(cell)

    stage_cells: dict[str, Any] = {}
    for stage, cfg in calibration["stages"].items():
        code = cfg["age_group_code"][pumf.source]
        cell = next(c for c in cells if c["balance_var"] == cfg["balance_var"] and c["age_group_code"] == code)
        if not cell["n_holders"]:
            raise SfsError(f"{pumf.source}: no holders of {cfg['balance_var']} in age group {code}")
        stage_cells[stage] = {
            "age": stages[stage]["age"], "account_type": stages[stage]["account_type"],
            "age_group_var": age_var, "age_group_code": code, "age_group_label": cell["age_group_label"],
            "balance_var": cfg["balance_var"], "balance_label": pumf.variables[cfg["balance_var"]].label,
            "weight_var": weight_var, "n_unweighted": cell["n_holders"],
            "weighted_median_raw": cell["median"],
        }

    def describe(name: str) -> dict[str, str]:
        v = pumf.variables[name]
        return {"name": v.name, "label": v.label, "columns": v.columns}

    return {
        "source": pumf.source,
        "year": pumf.year,
        "files": {"data": _file_record(pumf.data_path),
                  **{role: _file_record(p) for role, p in pumf.codebook_paths.items()}},
        "n_records": len(records),
        "variables": {"weight": describe(weight_var), "age_group": describe(age_var),
                      "balances": [describe(v) for v in balance_vars]},
        "missing_codes": list(calibration["missing_codes"]),
        "population": calibration["population"],
        "statistic": "PWEIGHT-weighted quantile: the smallest balance whose cumulative weight "
                     "share among holders reaches q",
        "quantiles": list(quantiles),
        "age_groups": [{"code": b.code, "label": b.label, "min_age": b.min_age, "max_age": b.max_age}
                       for b in bands.values()],
        "n_age_group_not_stated": sum(1 for r in records if r[age_var] not in bands),
        "cells": cells,
        "stages": stage_cells,
    }


def _code(value: float) -> str:
    """A special code as written in the codebook: 999999999996, 9999999.9996."""
    return str(int(value)) if value.is_integer() else repr(value)


def _quantile_key(q: float) -> str:
    return "median" if q == 0.5 else f"p{round(q * 100):02d}"


def _file_record(path: Path) -> dict[str, str]:
    return {"path": _display_path(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _display_path(path: Path) -> str:
    """`path` relative to the project root when it lies inside it, else absolute."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(paths.PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


# ------------------------------------------------------------------ outputs

def calibration_record(benchmark: Mapping[str, Any], data_root: Path | None = None) -> dict[str, Any]:
    """The content of data/processed/sfs_calibration.json."""
    cfg, stages = benchmark["amount_calibration"], benchmark["stages"]
    pumf, skipped = select_pumf(cfg, stages, data_root)
    return {"spec_version": benchmark["spec_version"], "fallback_used": pumf.source != cfg["source"],
            "skipped_sources": skipped, **calibrate(pumf, cfg, stages)}


def inspect_lines(benchmark: Mapping[str, Any], data_root: Path | None = None) -> list[str]:
    """Codebook entries matching TFSA|RRSP|RRIF|AGE|WEIGHT|WGT, with the configured roles."""
    cfg, stages = benchmark["amount_calibration"], benchmark["stages"]
    pumf, skipped = select_pumf(cfg, stages, data_root)
    roles: dict[str, list[str]] = {cfg["weight_var"]: ["weight"], cfg["age_group_var"]: ["age group"]}
    for stage, s in cfg["stages"].items():
        roles.setdefault(s["balance_var"], []).append(f"balance, {stage}")
    lines = [f"source: {pumf.source} (SFS {pumf.year})" + (" [fallback]" if skipped else ""),
             f"data: {_display_path(pumf.data_path)}",
             *(f"{role}: {_display_path(p)}" for role, p in pumf.codebook_paths.items()),
             *(f"skipped {s['source']}: {s['reason']}" for s in skipped), ""]
    lines.append(f"{'variable':<10} {'columns':>9}  {'type':<4}  label")
    for v in pumf.variables.values():
        if not (INSPECT_NAME_PATTERN.search(v.name) or INSPECT_LABEL_PATTERN.search(v.label)):
            continue
        role = f"   <- {', '.join(roles[v.name])}" if v.name in roles else ""
        lines.append(f"{v.name:<10} {v.columns:>9}  {'text' if v.is_text else 'num':<4}  {v.label}{role}")
        if v.name == cfg["age_group_var"]:
            chosen = {s["age_group_code"][pumf.source]: stage for stage, s in cfg["stages"].items()}
            lines += [f"{'':24}{code} = {label}" + (f"   <- {chosen[code]}" if code in chosen else "")
                      for code, label in v.value_labels.items()]
        elif v.name in roles and v.missing is not None:
            lines.append(f"{'':24}special codes {_code(v.missing[0])}-{_code(v.missing[1])}")
    return lines


def write_calibration(out_dir: str | Path | None = None, data_root: Path | None = None,
                      benchmark: Mapping[str, Any] | None = None) -> dict[Path, bool]:
    """Write sfs_calibration.json into `out_dir` (default data/processed/).

    Idempotent: the file is left untouched when its content would not change. Returns the
    output path and whether it was (re)written.
    """
    bench = benchmark if benchmark is not None else io.read_config("benchmark")
    record = calibration_record(bench, data_root)
    path = (Path(out_dir) if out_dir is not None else paths.DATA_PROCESSED) / CALIBRATION_FILENAME
    changed = not (path.is_file() and io.load_json(path) == record)
    if changed:
        io.save_json(path, record)
    log.info("SFS calibration built", extra={"source": record["source"], "n_records": record["n_records"],
                                             **{f"median_{s}": c["weighted_median_raw"]
                                                for s, c in record["stages"].items()}})
    return {path: changed}
