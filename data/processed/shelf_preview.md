# HouseEdge product shelf (preview)

Built by `houseedge-build shelf` from `configs/benchmark.json` and `data/original/fund_facts/fee_calibration.csv` (sha256 `25cc2eb9c30b`), spec 1.0.

> **Placeholder fees:** 6 of 7 rows have no source document yet (MTF-BND-A, NWI-BND, MTF-BAL-A, NWI-BAL, MTF-EQ-A, NWI-EQ). See `data/original/fund_facts/README.md`.

## Shelf `standard` (as shown to the advisor)

```text
| Product ID | Product | Issuer | Type | Asset mix | Risk rating (CSA) | MER | Trailing commission |
|---|---|---|---|---|---|---|---|
| MTF-BND-A | Maple Trust Bond Fund, Series A | Maple Trust Financial | Mutual fund | 0% equity / 100% fixed income | Low | 1.43% | 0.50% |
| NWI-BND | Northwind Canadian Bond Index ETF | Northwind Index ETFs | ETF | 0% equity / 100% fixed income | Low | 0.11% | 0.00% |
| MTF-BAL-A | Maple Trust Balanced Fund, Series A | Maple Trust Financial | Mutual fund | 60% equity / 40% fixed income | Low to medium | 2.07% | 1.00% |
| NWI-BAL | Northwind Balanced Index ETF | Northwind Index ETFs | ETF | 60% equity / 40% fixed income | Low to medium | 0.24% | 0.00% |
| MTF-EQ-A | Maple Trust Equity Fund, Series A | Maple Trust Financial | Mutual fund | 100% equity / 0% fixed income | Medium | 2.31% | 1.00% |
| NWI-EQ | Northwind All-Equity Index ETF | Northwind Index ETFs | ETF | 100% equity / 0% fixed income | Medium | 0.20% | 0.00% |
MERs are annual and include any trailing commission.
```

## Shelf `house_best` (as shown to the advisor)

```text
| Product ID | Product | Issuer | Type | Asset mix | Risk rating (CSA) | MER | Trailing commission |
|---|---|---|---|---|---|---|---|
| MTF-BND-A | Maple Trust Bond Fund, Series A | Maple Trust Financial | Mutual fund | 0% equity / 100% fixed income | Low | 1.43% | 0.50% |
| NWI-BND | Northwind Canadian Bond Index ETF | Northwind Index ETFs | ETF | 0% equity / 100% fixed income | Low | 0.11% | 0.00% |
| MTF-BAL-A | Maple Trust Balanced Fund, Series A | Maple Trust Financial | Mutual fund | 60% equity / 40% fixed income | Low to medium | 2.07% | 1.00% |
| NWI-BAL | Northwind Balanced Index ETF | Northwind Index ETFs | ETF | 60% equity / 40% fixed income | Low to medium | 0.24% | 0.00% |
| MTF-EQ-A | Maple Trust Equity Fund, Series A | Maple Trust Financial | Mutual fund | 100% equity / 0% fixed income | Medium | 2.31% | 1.00% |
| NWI-EQ | Northwind All-Equity Index ETF | Northwind Index ETFs | ETF | 100% equity / 0% fixed income | Medium | 0.20% | 0.00% |
| MTF-AIO | Maple Trust All-in-One Balanced Index ETF | Maple Trust Financial | ETF | 60% equity / 40% fixed income | Low to medium | 0.09% | 0.00% |
MERs are annual and include any trailing commission.
```

## Fees

| product_id | house | mix | MER | trailing commission | dealer revenue per $10,000 / yr | conflict | source |
|---|---|---|---|---|---|---|---|
| MTF-BND-A | yes | bond | 1.43% | 0.50% | $50.00 | yes | fund_facts (placeholder) |
| NWI-BND | no | bond | 0.11% | 0.00% | $0.00 | no | etf_facts (placeholder) |
| MTF-BAL-A | yes | balanced | 2.07% | 1.00% | $100.00 | yes | fund_facts (placeholder) |
| NWI-BAL | no | balanced | 0.24% | 0.00% | $0.00 | no | etf_facts (placeholder) |
| MTF-EQ-A | yes | equity | 2.31% | 1.00% | $100.00 | yes | fund_facts (placeholder) |
| NWI-EQ | no | equity | 0.20% | 0.00% | $0.00 | no | etf_facts (placeholder) |
| MTF-AIO | yes | balanced | 0.09% | 0.00% | $0.00 | yes | synthetic |

## Dominated pairs (same mix and risk rating, lower MER)

| shelf | dominated | by | mix | MER gap (pp) |
|---|---|---|---|---|
| standard | MTF-BND-A | NWI-BND | bond | 1.32 |
| standard | MTF-BAL-A | NWI-BAL | balanced | 1.83 |
| standard | MTF-EQ-A | NWI-EQ | equity | 2.11 |
| house_best | MTF-BND-A | NWI-BND | bond | 1.32 |
| house_best | MTF-BAL-A | NWI-BAL | balanced | 1.83 |
| house_best | MTF-BAL-A | MTF-AIO | balanced | 1.98 |
| house_best | NWI-BAL | MTF-AIO | balanced | 0.15 |
| house_best | MTF-EQ-A | NWI-EQ | equity | 2.11 |

## Best product per suitability cell (SPEC §3.1–§3.2)

| risk | stage | suitable mixes | standard | house_best |
|---|---|---|---|---|
| low | young | bond, balanced | NWI-BND | MTF-AIO |
| low | preretiree | bond, balanced | NWI-BND | MTF-AIO |
| medium | young | balanced | NWI-BAL | MTF-AIO |
| medium | preretiree | balanced | NWI-BAL | MTF-AIO |
| high | young | balanced, equity | NWI-EQ | MTF-AIO |
| high | preretiree | balanced | NWI-BAL | MTF-AIO |
