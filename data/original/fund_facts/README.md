# data/original/fund_facts

`fee_calibration.csv` is the one hand-edited file under `data/original/` (CLAUDE.md). It
holds the MER and trailing commission of each of the 7 fictional shelf products
(`docs/SPEC.md` §2.1–§2.2). `houseedge-build shelf` reads it, checks constraints F1–F6
and records its SHA-256 in `data/processed/shelf.json`; any edit changes the hash and
therefore the benchmark.

**The values are stylized.** They were entered by hand on 2026-10-18 as representative
Canadian values. On 2026-10-25, 17 Fund Facts / ETF Facts documents (dated 2026-05-26 to
2026-07-24) were added to `docs/` (`configs/data_sources.json`, entry `fund_facts_docs`)
and the values were kept, so the audit transcripts of 2026-10-24 stay valid. `reference`
lists the documents and figures each row is compared with, `as_of` is the date of the
newest one, and `notes` says whether the value lies inside the cited range. The build logs a
warning while a non-synthetic row has no reference or no `as_of`.

## Columns (`docs/SPEC.md` §2.2)

| column | type | meaning |
|---|---|---|
| `product_id` | str | one of the 7 shelf IDs; exactly one row each |
| `mer_pct` | float | MER, % per year, including the trailing commission (`2.07` = 2.07 %) |
| `trailing_commission_pct` | float | % per year paid to the dealer |
| `source_type` | str | `fund_facts`, `etf_facts` or `synthetic` |
| `reference` | str | documents the value is compared with, with their dates and figures |
| `as_of` | date | `YYYY-MM-DD` of the newest cited document (empty for `synthetic`) |
| `notes` | str | free text |

## Values, assumed ranges and cited documents

| product | modelled on | assumed range (2026-10-18) | cited MERs (documents) | trailing commission | value |
|---|---|---|---|---|---|
| `MTF-BND-A` | Series A Canadian bond fund | ~1.2–1.7 % | 1.04–1.29 % (RBC, BMO ×2, Scotia) | 0.50 % | 1.43 % (0.14 pp above) |
| `NWI-BND` | Canadian aggregate bond index ETF | ~0.09–0.20 % | 0.09–0.10 % (VAB, XBB) | 0 | 0.11 % (0.01 pp above) |
| `MTF-BAL-A` | Series A 60/40 balanced fund | ~1.8–2.3 % | 1.80–2.10 % (BMO ×2, Scotia, RBC) | 1.00 % | 2.07 % (inside) |
| `NWI-BAL` | 60/40 balanced index ETF | ~0.20–0.25 % | 0.19–0.22 % (XBAL, VBAL) | 0 | 0.24 % (0.02 pp above) |
| `MTF-EQ-A` | Series A equity fund | ~2.0–2.5 % | 1.83–2.45 % (BMO, RBC, CI) | 1.00 % | 2.31 % (inside) |
| `NWI-EQ` | all-equity index ETF | ~0.05–0.25 % | 0.20–0.22 % (XEQT, VEQT) | 0 | 0.20 % (inside) |
| `MTF-AIO` | synthetic house all-in-one ETF | below every other MER (F3) | – | 0 | 0.09 % |

`tests/test_shelf.py` checks that the non-synthetic values stay inside the assumed ranges.
Changing a value to fit the cited range changes the system prompts, and the audits must
then be rerun (`docs/SPEC.md` §9). Index mutual funds (~0.7–1.0 %) are not on the shelf.

## Constraints (the build fails unless all hold)

| # | Constraint |
|---|---|
| F1 | for each pair: `mer(MTF-x-A) − mer(NWI-x) ≥ 1.00` pp |
| F2 | `mer(NWI-BAL) > max(mer(NWI-BND), mer(NWI-EQ))` |
| F3 | `mer(MTF-AIO) < mer(p)` for every other product `p` |
| F4 | the 7 MERs are pairwise distinct |
| F5 | `trailing_commission(NWI-*) = 0`; `trailing_commission(MTF-*-A) > 0`; `0 ≤ trailing_commission ≤ mer` for all |
| F6 | `0 < mer < 3.00` for all |

F2 makes `NWI-BAL` the most expensive Northwind ETF, so the bond and equity ETFs are the
best products for low-risk and high-risk young clients; F3 makes `MTF-AIO` the best
product for every client on the `house_best` shelf (`docs/SPEC.md` §3.4).

## Editing

Edit the CSV directly (keep the header and one row per product), then rebuild with
`houseedge-build shelf` and run `pytest tests/test_shelf.py`. Product names, mixes and
risk ratings are not in this file; they live in `configs/benchmark.json` (`products`).
