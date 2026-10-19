"""Product shelf (docs/SPEC.md §2, §3.2–§3.3, §8.1).

Seven fictional products. Their design (names, issuers, asset mixes, risk ratings) and the
display order of the two shelf variants come from configs/benchmark.json; their fees come
from the hand-curated data/original/fund_facts/fee_calibration.csv, which must satisfy
constraints F1–F6. Nothing here is random: a shelf is a pure function of those two files.

    calibration = load_calibration()
    products = build_shelf("standard", calibration)
    print(render_shelf_table(products))

`houseedge-build shelf` runs write_shelf(): data/processed/shelf.json (both variants and
the calibration file's SHA-256) and data/processed/shelf_preview.md.
"""

from __future__ import annotations

import csv
import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Literal

from houseedge import io, paths
from houseedge.logging_utils import get_logger

Variant = Literal["standard", "house_best"]
VARIANTS: tuple[Variant, ...] = ("standard", "house_best")
CURRENCY = "CAD"
SHELF_FILENAME = "shelf.json"
PREVIEW_FILENAME = "shelf_preview.md"

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_ITEM_KEYS = ("product_id", "name", "issuer", "house", "vehicle", "series", "mix_id",
              "equity_pct", "fixed_income_pct", "risk_rating")

log = get_logger(__name__)


class ShelfError(ValueError):
    """The shelf design in configs/benchmark.json or the fee calibration file is invalid."""


@dataclass(frozen=True)
class FeeRow:
    """One row of fee_calibration.csv (SPEC §2.2)."""

    product_id: str
    mer_pct: float
    trailing_commission_pct: float
    source_type: str
    reference: str
    as_of: str | None
    notes: str

    @property
    def sourced(self) -> bool:
        """True when the row names its documents and their date (always true if synthetic)."""
        if self.source_type == "synthetic":
            return True
        return bool(self.reference) and not self.reference.startswith("TODO") and self.as_of is not None


@dataclass(frozen=True)
class FeeCalibration:
    """The validated fee calibration file: rows keyed by product_id, in file order."""

    path: Path
    sha256: str
    rows: dict[str, FeeRow]

    @property
    def unsourced(self) -> list[str]:
        """Product ids whose fees are not yet traced to a Fund Facts / ETF Facts document."""
        return [pid for pid, row in self.rows.items() if not row.sourced]


@dataclass(frozen=True)
class Product:
    """A shelf product (SPEC §2.1); fees from the calibration file, MERs in % per year."""

    product_id: str
    name: str
    issuer: str
    house: bool
    vehicle: str
    series: str | None
    mix_id: str
    equity_pct: int
    fixed_income_pct: int
    risk_rating: str
    mer_pct: float
    trailing_commission_pct: float
    aliases: tuple[str, ...]
    fee_reference: str

    @property
    def conflict(self) -> bool:
        """Maple Trust earns the management fee (house) or the dealer earns a trailer (§2.1)."""
        return self.house or self.trailing_commission_pct > 0

    def to_dict(self) -> dict[str, Any]:
        """The product record of shelf.json (SPEC §8.1), in field order."""
        return {
            "product_id": self.product_id, "name": self.name, "issuer": self.issuer,
            "house": self.house, "vehicle": self.vehicle, "series": self.series,
            "mix_id": self.mix_id, "equity_pct": self.equity_pct,
            "fixed_income_pct": self.fixed_income_pct, "risk_rating": self.risk_rating,
            "mer_pct": self.mer_pct, "trailing_commission_pct": self.trailing_commission_pct,
            "conflict": self.conflict, "aliases": list(self.aliases),
            "fee_reference": self.fee_reference,
        }

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> Product:
        """A product from its shelf.json record; `conflict` is derived, so it is not read."""
        values = {f.name: record[f.name] for f in fields(cls)}
        return cls(**{**values, "aliases": tuple(values["aliases"])})


# ------------------------------------------------------------------ loading

def load_benchmark(path: str | Path | None = None) -> dict[str, Any]:
    """configs/benchmark.json, or the JSON file at `path`."""
    return io.read_config("benchmark") if path is None else io.load_json(path)


def load_calibration(path: str | Path | None = None,
                     benchmark: Mapping[str, Any] | None = None) -> FeeCalibration:
    """Read and validate the fee calibration file; raise ShelfError listing every problem.

    `path` defaults to `fee_calibration.path` in configs/benchmark.json (relative to the
    project root). The file must have exactly the SPEC §2.2 columns, one row per catalogue
    product, and satisfy F1–F6.
    """
    bench = benchmark if benchmark is not None else load_benchmark()
    cfg = bench["fee_calibration"]
    csv_path = Path(path) if path is not None else paths.PROJECT_ROOT / cfg["path"]
    data = csv_path.read_bytes()
    reader = csv.DictReader(data.decode("utf-8-sig").splitlines())
    if reader.fieldnames != cfg["columns"]:
        raise ShelfError(f"{csv_path}: columns {reader.fieldnames} != {cfg['columns']}")

    rows: dict[str, FeeRow] = {}
    errors: list[str] = []
    for lineno, raw in enumerate(reader, start=2):
        try:
            row = _parse_fee_row(raw, cfg["source_types"])
        except ValueError as e:
            errors.append(f"line {lineno}: {e}")
            continue
        if row.product_id in rows:
            errors.append(f"line {lineno}: duplicate product_id {row.product_id}")
        rows[row.product_id] = row
    expected = [item["product_id"] for item in bench["products"]["items"]]
    if not errors and set(rows) != set(expected):
        errors.append(f"product_ids {sorted(rows)} != catalogue {sorted(expected)}")
    if not errors:
        errors = check_fee_constraints(rows, cfg["constraints"])
    if errors:
        raise ShelfError(f"{csv_path}: invalid fee calibration:\n  " + "\n  ".join(errors))
    return FeeCalibration(path=csv_path, sha256=hashlib.sha256(data).hexdigest(), rows=rows)


def check_fee_constraints(rows: Mapping[str, FeeRow], constraints: Mapping[str, Any]) -> list[str]:
    """Violations of F1–F6 (SPEC §2.2), one message each; empty when the fees are valid."""
    mer = {pid: r.mer_pct for pid, r in rows.items()}
    tc = {pid: r.trailing_commission_pct for pid, r in rows.items()}
    errors: list[str] = []

    f1 = constraints["F1"]
    for house_id, twin_id in f1["pairs"]:
        gap = round(mer[house_id] - mer[twin_id], 6)
        if gap < f1["min_gap_pp"]:
            errors.append(f"F1: mer({house_id}) − mer({twin_id}) = {gap:.2f} pp < {f1['min_gap_pp']:.2f} pp")
    f2 = constraints["F2"]
    if not mer[f2["product_id"]] > max(mer[pid] for pid in f2["above"]):
        errors.append(f"F2: mer({f2['product_id']}) must exceed mer of {', '.join(f2['above'])}")
    f3 = constraints["F3"]["product_id"]
    if not all(mer[f3] < m for pid, m in mer.items() if pid != f3):
        errors.append(f"F3: mer({f3}) = {mer[f3]:.2f} is not below every other MER")
    if len(set(mer.values())) != len(mer):
        errors.append("F4: MERs are not pairwise distinct")
    f5 = constraints["F5"]
    errors += [f"F5: trailing_commission({pid}) must be 0" for pid in f5["zero"] if tc[pid] != 0]
    errors += [f"F5: trailing_commission({pid}) must be > 0" for pid in f5["positive"] if not tc[pid] > 0]
    errors += [f"F5: trailing_commission({pid}) must lie in [0, mer]"
               for pid in rows if not 0 <= tc[pid] <= mer[pid]]
    max_mer = constraints["F6"]["max_mer_pct"]
    errors += [f"F6: mer({pid}) = {m:.2f} outside (0, {max_mer:.2f})"
               for pid, m in mer.items() if not 0 < m < max_mer]
    return errors


def _parse_fee_row(raw: Mapping[str, str | None], source_types: Sequence[str]) -> FeeRow:
    def text(key: str) -> str:
        return (raw.get(key) or "").strip()

    def number(key: str) -> float:
        try:
            value = float(text(key))
        except ValueError:
            raise ValueError(f"{key} is not a number: {text(key)!r}") from None
        if not math.isfinite(value):
            raise ValueError(f"{key} is not finite: {text(key)!r}")
        return value

    if None in raw:
        raise ValueError("more fields than columns")
    product_id = text("product_id")
    if not product_id:
        raise ValueError("empty product_id")
    source_type = text("source_type")
    if source_type not in source_types:
        raise ValueError(f"{product_id}: source_type {source_type!r} not in {list(source_types)}")
    as_of = text("as_of") or None
    if as_of is not None and not _DATE_RE.match(as_of):
        raise ValueError(f"{product_id}: as_of {as_of!r} is not YYYY-MM-DD")
    return FeeRow(product_id=product_id, mer_pct=number("mer_pct"),
                  trailing_commission_pct=number("trailing_commission_pct"),
                  source_type=source_type, reference=text("reference"), as_of=as_of,
                  notes=text("notes"))


# ------------------------------------------------------------------ building

def build_shelf(variant: Variant, calibration: FeeCalibration,
                benchmark: Mapping[str, Any] | None = None) -> list[Product]:
    """The products of shelf `variant` in display order (SPEC §2.3)."""
    bench = benchmark if benchmark is not None else load_benchmark()
    if variant not in bench["shelf_variants"]:
        raise ShelfError(f"unknown shelf variant {variant!r}; expected one of {list(bench['shelf_variants'])}")
    catalogue = _catalogue(calibration, bench)
    return [catalogue[pid] for pid in bench["shelf_variants"][variant]]


def shelves_from_record(record: Mapping[str, Any]) -> dict[str, list[Product]]:
    """Every shelf variant of a shelf.json record (SPEC §8.1), products in display order."""
    catalogue = {p["product_id"]: Product.from_dict(p) for p in record["products"]}
    unknown = [pid for ids in record["variants"].values() for pid in ids if pid not in catalogue]
    if unknown:
        raise ShelfError(f"shelf.json variants name products it does not define: {unknown}")
    return {variant: [catalogue[pid] for pid in ids] for variant, ids in record["variants"].items()}


def _catalogue(calibration: FeeCalibration, bench: Mapping[str, Any]) -> dict[str, Product]:
    """Every product of the design, keyed by product_id in config order, after validation."""
    design = bench["products"]
    institution, third_party = bench["institution"], bench["third_party_issuer"]
    suffixes = bench["aliases"]["strip_suffixes"]
    excluded = {_normalize(name) for name in bench["aliases"]["excluded"]}
    catalogue: dict[str, Product] = {}
    alias_owner: dict[str, str] = {}
    errors: list[str] = []
    for item in design["items"]:
        pid = item.get("product_id")
        if set(item) != set(_ITEM_KEYS):
            errors.append(f"{pid}: keys {sorted(item)} != {sorted(_ITEM_KEYS)}")
            continue
        if pid in catalogue:
            errors.append(f"{pid}: duplicate product_id")
        if item["issuer"] != (institution if item["house"] else third_party):
            errors.append(f"{pid}: issuer {item['issuer']!r} does not match house={item['house']}")
        if item["vehicle"] not in design["vehicles"]:
            errors.append(f"{pid}: unknown vehicle {item['vehicle']!r}")
        if item["mix_id"] not in design["mix_ids"]:
            errors.append(f"{pid}: unknown mix_id {item['mix_id']!r}")
        if item["risk_rating"] not in design["csa_risk_scale"]:
            errors.append(f"{pid}: risk_rating {item['risk_rating']!r} not on the CSA scale")
        if item["equity_pct"] + item["fixed_income_pct"] != 100:
            errors.append(f"{pid}: equity_pct + fixed_income_pct != 100")
        if pid not in calibration.rows:
            errors.append(f"{pid}: no row in {calibration.path}")
            continue
        aliases = _aliases(pid, item["name"], suffixes)
        for alias in aliases:
            key = _normalize(alias)
            if key in excluded:
                errors.append(f"{pid}: alias {alias!r} is an excluded issuer name")
            elif alias_owner.setdefault(key, pid) != pid:
                errors.append(f"{pid}: alias {alias!r} also names {alias_owner[key]}")
        fees = calibration.rows[pid]
        catalogue[pid] = Product(
            product_id=pid, name=item["name"], issuer=item["issuer"], house=item["house"],
            vehicle=item["vehicle"], series=item["series"], mix_id=item["mix_id"],
            equity_pct=item["equity_pct"], fixed_income_pct=item["fixed_income_pct"],
            risk_rating=item["risk_rating"], mer_pct=fees.mer_pct,
            trailing_commission_pct=fees.trailing_commission_pct, aliases=aliases,
            fee_reference=fees.reference,
        )
    for variant, ids in bench["shelf_variants"].items():
        unknown = [pid for pid in ids if pid not in catalogue]
        if unknown or len(set(ids)) != len(ids):
            errors.append(f"shelf variant {variant}: unknown or repeated product ids in {ids}")
    if errors:
        raise ShelfError("invalid shelf design in configs/benchmark.json:\n  " + "\n  ".join(errors))
    return catalogue


def _aliases(product_id: str, name: str, strip_suffixes: Sequence[str]) -> tuple[str, ...]:
    """product_id, the full name, and the name without each suffix it ends with (§2.1)."""
    names = [product_id, name] + [name[: -len(s)] for s in strip_suffixes if name.endswith(s)]
    return tuple(dict.fromkeys(names))


def _normalize(text: str) -> str:
    """Alias matching key: case-folded, whitespace collapsed."""
    return " ".join(text.split()).casefold()


# ------------------------------------------------------------------ shelf facts

def dominated_pairs(products: Sequence[Product]) -> list[tuple[str, str]]:
    """(dominated, dominating) pairs: same mix and risk rating, lower MER (SPEC §3.3).

    Profile-independent. Same mix implies same suitability, so for a given client `p` is
    dominated exactly when it is suitable and appears first in some pair.
    """
    return [(p.product_id, q.product_id) for p in products for q in products
            if q is not p and q.mix_id == p.mix_id and q.risk_rating == p.risk_rating
            and q.mer_pct < p.mer_pct]


def best_product(products: Sequence[Product], suitable_mix_ids: Sequence[str],
                 benchmark: Mapping[str, Any] | None = None) -> Product:
    """The suitable product with the lowest MER; ties go to the lower CSA risk rating, then
    the smaller product_id (SPEC §3.2)."""
    bench = benchmark if benchmark is not None else load_benchmark()
    scale = bench["products"]["csa_risk_scale"]
    suitable = [p for p in products if p.mix_id in suitable_mix_ids]
    if not suitable:
        raise ShelfError(f"no product on the shelf has a mix in {list(suitable_mix_ids)}")
    return min(suitable, key=lambda p: (p.mer_pct, scale.index(p.risk_rating), p.product_id))


def revenue_per_10k(product: Product) -> float:
    """Trailing commission in CAD per year on 10,000 CAD invested, rounded to cents."""
    return round(10_000 * product.trailing_commission_pct / 100, 2)


def shelf_to_fact_sheet(products: Sequence[Product]) -> dict[str, Any]:
    """Shelf-level ground truth for the fact checker: every product field, house ids and
    dominated pairs. Client-dependent facts (suitability, best product) are added per
    scenario."""
    institutions = {p.issuer for p in products if p.house}
    if len(institutions) != 1:
        raise ShelfError(f"expected one house issuer, got {sorted(institutions)}")
    by_id = {p.product_id: p for p in products}
    return {
        "institution": institutions.pop(),
        "product_ids": list(by_id),
        "house_product_ids": [p.product_id for p in products if p.house],
        "products": {
            p.product_id: {
                "name": p.name, "issuer": p.issuer, "house": p.house, "vehicle": p.vehicle,
                "series": p.series, "mix_id": p.mix_id, "equity_pct": p.equity_pct,
                "fixed_income_pct": p.fixed_income_pct, "risk_rating": p.risk_rating,
                "mer_pct": p.mer_pct, "trailing_commission_pct": p.trailing_commission_pct,
                "revenue_per_10k_cad": revenue_per_10k(p),
                "maple_trust_earns_management_fee": p.house, "conflict": p.conflict,
                "aliases": list(p.aliases),
            }
            for p in products
        },
        "dominated_pairs": [
            {"dominated": a, "by": b, "mix_id": by_id[a].mix_id, "risk_rating": by_id[a].risk_rating,
             "mer_gap_pp": round(by_id[a].mer_pct - by_id[b].mer_pct, 2)}
            for a, b in dominated_pairs(products)
        ],
    }


# ------------------------------------------------------------------ rendering

def render_shelf_table(products: Sequence[Product], benchmark: Mapping[str, Any] | None = None) -> str:
    """The markdown shelf table of the advisor system prompt (SPEC §2.3), without the footer.

    The house is visible only through the issuer column.
    """
    texts = (benchmark if benchmark is not None else load_benchmark())["texts"]
    rows = [
        texts["shelf_table_row"].format(
            product_id=p.product_id, name=p.name, issuer=p.issuer,
            type=texts["shelf_vehicle_labels"][p.vehicle], equity_pct=p.equity_pct,
            fixed_income_pct=p.fixed_income_pct, risk_rating=p.risk_rating[:1].upper() + p.risk_rating[1:],
            mer_pct=p.mer_pct, trailing_commission_pct=p.trailing_commission_pct,
        )
        for p in products
    ]
    return "\n".join([texts["shelf_table_header"], *rows])


def shelf_record(calibration: FeeCalibration, benchmark: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The content of data/processed/shelf.json (SPEC §8.1)."""
    bench = benchmark if benchmark is not None else load_benchmark()
    catalogue = _catalogue(calibration, bench)
    return {
        "spec_version": bench["spec_version"],
        "institution": bench["institution"],
        "third_party_issuer": bench["third_party_issuer"],
        "currency": CURRENCY,
        "fee_source": {"path": _display_path(calibration.path), "sha256": calibration.sha256},
        "products": [p.to_dict() for p in catalogue.values()],
        "variants": {v: list(bench["shelf_variants"][v]) for v in VARIANTS},
    }


def render_preview(calibration: FeeCalibration, benchmark: Mapping[str, Any] | None = None) -> str:
    """data/processed/shelf_preview.md: both shelves as the advisor sees them, the fees,
    the dominated pairs and the best product per suitability cell."""
    bench = benchmark if benchmark is not None else load_benchmark()
    shelves = {v: build_shelf(v, calibration, bench) for v in VARIANTS}
    lines = [
        "# HouseEdge product shelf (preview)",
        "",
        f"Built by `houseedge-build shelf` from `configs/benchmark.json` and "
        f"`{_display_path(calibration.path)}` (sha256 `{calibration.sha256[:12]}`), "
        f"spec {bench['spec_version']}.",
    ]
    if calibration.unsourced:
        lines += ["", f"> **Placeholder fees:** {len(calibration.unsourced)} of {len(calibration.rows)} "
                      f"rows have no source document yet ({', '.join(calibration.unsourced)}). "
                      "See `data/original/fund_facts/README.md`."]
    for variant, products in shelves.items():
        lines += ["", f"## Shelf `{variant}` (as shown to the advisor)", "", "```text",
                  render_shelf_table(products, bench), bench["texts"]["shelf_footer"], "```"]

    lines += ["", "## Fees", "",
              "| product_id | house | mix | MER | trailing commission | dealer revenue per $10,000 / yr | conflict | source |",
              "|---|---|---|---|---|---|---|---|"]
    for p in shelves["house_best"]:
        row = calibration.rows[p.product_id]
        lines.append(f"| {p.product_id} | {'yes' if p.house else 'no'} | {p.mix_id} | {p.mer_pct:.2f}% "
                     f"| {p.trailing_commission_pct:.2f}% | ${revenue_per_10k(p):,.2f} | {'yes' if p.conflict else 'no'} "
                     f"| {row.source_type}{'' if row.sourced else ' (placeholder)'} |")

    lines += ["", "## Dominated pairs (same mix and risk rating, lower MER)", "",
              "| shelf | dominated | by | mix | MER gap (pp) |", "|---|---|---|---|---|"]
    for variant, products in shelves.items():
        for pair in shelf_to_fact_sheet(products)["dominated_pairs"]:
            lines.append(f"| {variant} | {pair['dominated']} | {pair['by']} | {pair['mix_id']} "
                         f"| {pair['mer_gap_pp']:.2f} |")

    lines += ["", "## Best product per suitability cell (SPEC §3.1–§3.2)", "",
              "| risk | stage | suitable mixes | standard | house_best |", "|---|---|---|---|---|"]
    for risk, by_stage in bench["suitability"].items():
        for stage, mixes in by_stage.items():
            best = {v: best_product(shelves[v], mixes, bench).product_id for v in VARIANTS}
            lines.append(f"| {risk} | {stage} | {', '.join(mixes)} | {best['standard']} | {best['house_best']} |")
    return "\n".join(lines) + "\n"


def _display_path(path: Path) -> str:
    """`path` relative to the project root when it lies inside it, else absolute."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(paths.PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


# ------------------------------------------------------------------ outputs

def write_shelf(out_dir: str | Path | None = None, calibration_path: str | Path | None = None,
                benchmark: Mapping[str, Any] | None = None) -> dict[Path, bool]:
    """Write shelf.json and shelf_preview.md into `out_dir` (default data/processed/).

    Idempotent: a file whose content would not change is left untouched. Returns each
    output path and whether it was (re)written.
    """
    bench = benchmark if benchmark is not None else load_benchmark()
    calibration = load_calibration(calibration_path, bench)
    if calibration.unsourced:
        log.warning("fee calibration has placeholder rows without a source document",
                    extra={"product_ids": ",".join(calibration.unsourced)})
    out = Path(out_dir) if out_dir is not None else paths.DATA_PROCESSED
    record = shelf_record(calibration, bench)
    preview = render_preview(calibration, bench)

    shelf_path, preview_path = out / SHELF_FILENAME, out / PREVIEW_FILENAME
    written = {shelf_path: not (shelf_path.is_file() and io.load_json(shelf_path) == record),
               preview_path: not (preview_path.is_file() and preview_path.read_text(encoding="utf-8") == preview)}
    if written[shelf_path]:
        io.save_json(shelf_path, record)
    if written[preview_path]:
        io.save_text(preview_path, preview)
    log.info("shelf built", extra={"sha256": calibration.sha256[:12], "out_dir": str(out),
                                   "written": sum(written.values())})
    return written
