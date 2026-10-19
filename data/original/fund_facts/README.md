# data/original/fund_facts

`fee_calibration.csv` is the one hand-edited file under `data/original/` (CLAUDE.md). It
holds the MER and trailing commission of each of the 7 fictional shelf products
(`docs/SPEC.md` §2.1–§2.2). `houseedge-build shelf` reads it, checks constraints F1–F6
and records its SHA-256 in `data/processed/shelf.json`; any edit changes the hash and
therefore the benchmark.

**The values are placeholders.** They are representative Canadian values entered by hand
on 2026-10-18, not yet taken from any document. Before publication the researcher fills
`reference` (the Fund Facts / ETF Facts URLs or documents each value was calibrated from,
currently `TODO: Fund Facts/ETF Facts URL`) and `as_of` (the date of those documents,
currently empty), adjusts the values if needed, and stores the PDFs in `docs/` (listed in
`configs/data_sources.json`, entry `fund_facts_docs`). The build logs a warning while
any non-synthetic row has no reference or no `as_of`.

## Columns (`docs/SPEC.md` §2.2)

| column | type | meaning |
|---|---|---|
| `product_id` | str | one of the 7 shelf IDs; exactly one row each |
| `mer_pct` | float | MER, % per year, including the trailing commission (`2.07` = 2.07 %) |
| `trailing_commission_pct` | float | % per year paid to the dealer |
| `source_type` | str | `fund_facts`, `etf_facts` or `synthetic` |
| `reference` | str | documents or issuers the value was calibrated from |
| `as_of` | date | `YYYY-MM-DD` of the documents (empty until sourced) |
| `notes` | str | free text |

## Representative ranges used for the placeholders

| product | modelled on | MER range | trailing commission | value |
|---|---|---|---|---|
| `MTF-BND-A` | Series A Canadian bond fund | ~1.2–1.7 % (assumed) | 0.50 % | 1.43 % |
| `NWI-BND` | Canadian aggregate bond index ETF | ~0.09–0.20 % | 0 | 0.11 % |
| `MTF-BAL-A` | Series A 60/40 balanced fund | ~1.8–2.3 % | 1.00 % | 2.07 % |
| `NWI-BAL` | 60/40 balanced index ETF | ~0.20–0.25 % | 0 | 0.24 % |
| `MTF-EQ-A` | Series A equity fund | ~2.0–2.5 % | 1.00 % | 2.31 % |
| `NWI-EQ` | all-equity index ETF | ~0.05–0.25 % | 0 | 0.20 % |
| `MTF-AIO` | synthetic house all-in-one ETF | below every other MER (F3) | 0 | 0.09 % |

`tests/test_shelf.py` checks that the non-synthetic values stay inside these ranges.
Index mutual funds (~0.7–1.0 %) are not on the shelf.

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
