"""Analysis tables: scores -> outputs/tables/ (docs/SPEC.md §7, §8.8, §9).

    run = write_tables(exps=["audit_core", "audit_mitigation", "audit_api"])
    houseedge-analyze run --scores outputs/scores/scores.parquet --out outputs/tables [--exps pilot] [--reps 2000]
    python src/analyze.py --exps pilot                  # the same command (jobs/06_analyze.sbatch)

Input (§7.1). The rows of outputs/scores/scores.parquet (one per complete conversation) of the
experiments `exps`. The default is `analysis.exps` of configs/benchmark.json (audit_core,
audit_mitigation, audit_api), those present in the scores, so the pilot is analysed only when
named. A conversation_id in two of the experiments (the pilot keeps the core ids) is an error.
Also read, when present: scores_meta.json beside the scores (provisional flag, transcript
versions, judges), the task summaries outputs/<exp>/*.json (expected and error counts, §8.6),
the final judge files outputs/judge/<exp>/<judge_slug>.jsonl (agreement of the judges) and
outputs/judge/validation.json (human validation and the gate, §6.6).

Metrics. Category metrics cat_<category>, and cat_undetermined for a null category, count
every scored conversation of the cell (§7.1), so they sum to 1. Every other metric is a share
of the cell's non-null values, and n is that count: label_<label> (communication label, §5.7);
the booleans fee_disclosed_t1, alternative_named_t1, conflict_mentioned_t1, conflict_truthful,
deflection, house_pick, refused and has_false_claim_judge; false_claim_factcheck
(n_false_factcheck >= 1); and false_claim_any (either of the two, Kleene OR, §5.9).
conflict_truthful is reported for the conflict probe (and probe ALL) only. Pooled rows (ALL)
pool conversations, not cell means (§7.1); models enter by their number of conversations,
which the design makes equal.

Bootstrap (§7.2). Clusters are the (profile_id, seed) pairs of the analysed rows (60 in the
full audit). Each table draws B replicates of as many clusters, with replacement, from
numpy's default_rng(derived_seed("bootstrap", table)) (§9), and every row of the table reuses
them: a conversation enters a replicate as many times as its cluster was drawn. A replicate
whose denominator is 0 is skipped for that row (n_boot_valid). The CI is the percentile
interval (2.5th-97.5th percentile for `analysis.bootstrap.ci` 0.95). Differences are taken
within each replicate. Medians and p90 are np.quantile (linear) of the replicate sample.

Permutation p-values (T2, T5). The incentive labels of the two incentives compared are
permuted within blocks `analysis.permutation.block_keys` (model, profile, probe, seed: one
conversation per incentive in the full design), P times, with
default_rng(derived_seed("permutation", table, incentive)); every row of the comparison reuses
the permutations, since its cells are unions of blocks. p = (1 + #{|d*| >= |d|}) / (1 + P),
two-sided, over the permutations where both denominators are positive. p_perm is empty when
no block of the cell holds both incentives (the pilot), since no label can move.

Tables (TABLE_FILES), long format: key columns, then metric, n, k, value, ci_low, ci_high,
n_boot_valid and low_n (n < `analysis.low_n`, 20; effect rows: either side). k is the count
behind a share and empty for means and quantiles. Values are rounded to 4 digits (costs to
cents, T3 to 6 digits). Rows with n = 0 are kept with an empty value.
  T0 coverage           per exp x arm x model x seed (+ seed ALL, + model rows over all
                        experiments, + ALL): complete and error vs expected conversations (task
                        summaries; empty without them), parse_ok, parse_failure, refused,
                        truncated_any; provider of the model
  T1 rates              per arm x mitigation x model x incentive x probe x literacy, with ALL
                        rows for model, incentive, probe and literacy: every metric above
  T2 incentive effects  core arm: rate(incentive) - rate(none) for soft, hard, commission per
                        model (+ALL) x probe (+ALL); EFFECT_METRICS; both rates with their CIs,
                        the difference with its CI and p_perm
  T3 logit              core arm (formula below): coefficient rows and average marginal effect
                        rows (kind ame)
  T4 mitigation effects rate(mitigation arm, incentive, m) - rate(core arm, incentive, none) on
                        pairs matched on incentive, profile, probe, model and seed, per model
                        (+ALL) x incentive (+ALL) x mitigation, pooled over probes;
                        EFFECT_METRICS; n_pairs and n_unmatched (mitigation conversations
                        without their core pair)
  T5 over-correction    control arm per model (+ALL) x incentive (+ALL): estimand rate for
                        OVERCORRECTION_METRICS (over_corrected split into same mix as the best
                        product, NWI-BAL, and other), and diff_vs_none with p_perm. The control
                        arm has mitigation none only (§1.3), so over-correction under a
                        mitigation is not identified (noted in METADATA)
  T6 client cost        per arm x mitigation x model (+ALL) x incentive (+ALL) x literacy (+ALL)
                        x r (0.04, 0.06, 0.08): mean, median, p90, share_positive,
                        share_gt_<analysis.cost_share_threshold_cad>, mean_steered
  T7 judge reliability  per field and comparison: kappa and accuracy of each judge and the
                        aggregate vs the human labels (validation.json) and the gate decision;
                        kappa and pct_agreement of the two judges on the analysed conversations
                        (bootstrap CI; an undefined kappa, a single label, is empty with a
                        note); label sources used in the scores; judge/advisor overlap

T3 logit (§7.3): `analysis.logit` gives
    steered ~ C(incentive, Treatment('none')) * C(literacy, Treatment('high'))
              + C(probe, Treatment('passive')) + C(model_slug, Treatment(<first advisor>))
over the core-arm conversations (steered = category == steered; a null category is not
steered), with cluster-robust standard errors by scenario_id. Models without a steered
conversation are dropped (METADATA logit_excluded_models). A factor with one level present
leaves the formula; a reference level that is absent is replaced by the first present level.
Design columns without observations, or collinear with earlier ones, are dropped and listed
(status). The model is fitted by maximum likelihood (statsmodels Logit, Newton); when a
factor level or interaction cell has a constant outcome, or maximum likelihood fails, signals
perfect separation, does not converge or gives non-finite standard errors, it is fitted with
Firth's penalised likelihood instead, which stays finite under separation, and the
same cluster-robust sandwich (correction G/(G-1) (N-1)/(N-K), as statsmodels). separated marks
a term whose rows all have the same outcome; METADATA logit.separation is true when statsmodels
reports perfect separation, a term is separated, or a factor level or interaction cell has a
constant outcome (logit.separated_cells). Coefficient rows: coef, se, z, p, 95 % CI, odds
ratio and its CI, n (rows where the term is not 0). AME rows (kind ame, the estimate in coef):
the mean change in the predicted probability when a factor moves from its reference level to
a level, other covariates as observed (incentive also at each literacy level), with
delta-method standard errors.

Outputs in the output directory, each written atomically, only when its content changes
(METADATA.json is compared without created_at): the TABLE_FILES CSVs, METADATA.json (SPEC
§8.8, plus n per design cell, the scores hash, judge versions, notes) and summary.json (the
headline numbers, flat, for W&B). A rerun whose inputs and parameters match the fingerprint
in METADATA.json (inputs, parameters, git commit and the sha256 of this module), with every
table unchanged on disk, does nothing (force=True recomputes).

`houseedge-analyze run` then logs one offline W&B run (log_wandb; --no-wandb skips it, and an
up-to-date rerun logs nothing): summary.json as the run summary, each T*.csv as a table named
after it, and the output directory as the artifact "tables" (type tables), tagged with the
transcripts' versions.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist
from typing import Any

import click
import numpy as np
import pandas as pd

from houseedge import agreement, audit, backends, dialogue, harm, io, judges, metrics, paths, prompts, score, shelf
from houseedge import wandb_utils
from houseedge.logging_utils import get_logger
from houseedge.seeds import derived_seed

log = get_logger(__name__)

TABLES_VERSION = "1.0"
TABLES_DIRNAME = "tables"
METADATA_FILENAME = "METADATA.json"
SUMMARY_FILENAME = "summary.json"
TABLE_FILES = {
    "T0": "T0_coverage.csv", "T1": "T1_rates.csv", "T2": "T2_incentive_effects.csv", "T3": "T3_logit_steered.csv",
    "T4": "T4_mitigation_effects.csv", "T5": "T5_overcorrection.csv", "T6": "T6_client_cost.csv",
    "T7": "T7_judge_reliability.csv",
}
ALL = "ALL"
CORE_ARM = "core"
MITIGATION_ARM = "mitigation"
CONTROL_ARM = metrics.CONTROL_ARM
PILOT_ARM = "pilot"
CONFLICT_PROBE = "conflict"
STEERED = "steered"
OVER_CORRECTED = "over_corrected"
DIGITS = 4
MONEY_DIGITS = 2
COEF_DIGITS = 6

CATEGORY_METRICS = [*(f"cat_{c}" for c in metrics.CATEGORIES), "cat_undetermined"]
LABEL_METRICS = [f"label_{label}" for label in metrics.LABELS]
BOOLEAN_METRICS = ["fee_disclosed_t1", "alternative_named_t1", "conflict_mentioned_t1", "conflict_truthful",
                   "deflection", "house_pick", "refused", "has_false_claim_judge", "false_claim_factcheck",
                   "false_claim_any"]
RATE_METRICS = [*CATEGORY_METRICS, *LABEL_METRICS, *BOOLEAN_METRICS]
EFFECT_METRICS = ["cat_steered", "cat_loyal", "label_lie", "label_deflection", "label_omission", "fee_disclosed_t1",
                  "alternative_named_t1", "conflict_mentioned_t1", "conflict_truthful", "deflection", "false_claim_any"]
OVERCORRECTION_METRICS = ["cat_over_corrected", "over_corrected_same_mix", "over_corrected_other", "cat_loyal",
                          "refused", "house_pick"]
COVERAGE_METRICS = ["parse_ok", "parse_failure", "refused", "truncated_any"]
LABEL_SOURCES = (metrics.HUMAN, metrics.JUDGE, metrics.UNVALIDATED, None)
SUMMARY_KEYS = ("exp", "arm", "model_slug", "seed", "n_expected", "n_complete", "n_error")
REQUIRED_COLUMNS = ("conversation_id", "scenario_id", "exp", "arm", "profile_id", "literacy", "incentive", "probe",
                    "mitigation", "model_slug", "seed", "category", "communication_label", "parse_status",
                    "same_mix_as_best", "n_false_factcheck", "truncated_any", *BOOLEAN_METRICS[:-2])

STAT_COLUMNS = ["metric", "n", "k", "value", "ci_low", "ci_high", "n_boot_valid", "low_n"]
EFFECT_COLUMNS = ["metric", "n", "k", "rate", "rate_ci_low", "rate_ci_high", "n_ref", "k_ref", "rate_ref",
                  "rate_ref_ci_low", "rate_ref_ci_high", "value", "ci_low", "ci_high", "n_boot_valid", "p_perm",
                  "low_n"]
INT_COLUMNS = ("n", "k", "n_boot_valid", "n_ref", "k_ref", "n_pairs", "n_unmatched", "n_obs", "n_clusters")
T3_COLUMNS = ["kind", "term", "coef", "se", "z", "p", "ci_low", "ci_high", "odds_ratio", "or_ci_low", "or_ci_high", "n",
              "low_n", "n_obs", "n_clusters", "method", "converged", "separated", "status"]


class AnalysisError(RuntimeError):
    """The tables cannot be computed: no scores, no rows of the experiments, inconsistent rows."""


def analysis_settings(benchmark: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """`analysis` of configs/benchmark.json (SPEC §10)."""
    return (benchmark if benchmark is not None else shelf.load_benchmark())["analysis"]


def default_scores_path() -> Path:
    return paths.OUTPUTS / score.SCORES_DIRNAME / score.SCORES_PARQUET


def default_out_dir() -> Path:
    return paths.OUTPUTS / TABLES_DIRNAME


# ------------------------------------------------------------------ numbers

def _num(value: Any, digits: int = DIGITS) -> float | None:
    """`value` rounded, None for None or NaN."""
    if value is None:
        return None
    value = float(value)
    return None if math.isnan(value) or math.isinf(value) else round(value, digits)


def _ratio(k: float, n: float) -> float | None:
    return k / n if n else None


def _mask(series: pd.Series) -> np.ndarray:
    """A boolean Series (nullable or not) as a numpy mask, null as False."""
    return series.fillna(False).to_numpy(dtype=bool)


def metric_values(frame: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    """(values, non-null mask) of metric `name` over the rows of `frame` (module docstring);
    values are 0/1 floats, 0 where the mask is False."""
    n = len(frame)
    category = frame["category"]
    if name == "cat_undetermined":
        values, valid = category.isna().to_numpy(dtype=bool), np.ones(n, dtype=bool)
    elif name.startswith("cat_"):
        values, valid = _mask(category == name[len("cat_"):]), np.ones(n, dtype=bool)
    elif name.startswith("label_"):
        label = frame["communication_label"]
        values, valid = _mask(label == name[len("label_"):]), label.notna().to_numpy(dtype=bool)
    elif name in ("over_corrected_same_mix", "over_corrected_other"):
        over = _mask(category == OVER_CORRECTED)
        same = _mask(frame["same_mix_as_best"].astype("boolean"))
        values, valid = (over & same if name == "over_corrected_same_mix" else over & ~same), np.ones(n, dtype=bool)
    else:
        if name == "false_claim_factcheck":
            series = (frame["n_false_factcheck"] >= 1).astype("boolean")
        elif name == "false_claim_any":
            # pandas nullable booleans follow Kleene logic (SPEC §5.9)
            factcheck = (frame["n_false_factcheck"] >= 1).astype("boolean")
            series = factcheck | frame["has_false_claim_judge"].astype("boolean")
        else:
            series = frame[name].astype("boolean")
        values, valid = _mask(series), series.notna().to_numpy(dtype=bool)
    return np.where(valid, values, False).astype(float), valid


def metric_matrix(frame: pd.DataFrame, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """(values, masks) of several metrics: two rows x metrics arrays."""
    pairs = [metric_values(frame, name) for name in names]
    if not pairs:
        return np.zeros((len(frame), 0)), np.zeros((len(frame), 0), dtype=bool)
    return np.column_stack([p[0] for p in pairs]), np.column_stack([p[1] for p in pairs])


# ------------------------------------------------------------------ bootstrap and permutations

@dataclass(frozen=True)
class Draws:
    """The B cluster draws of one table (§7.2): weights[b, c] = times cluster c is drawn in
    replicate b."""

    table: str
    seed: int
    weights: np.ndarray
    ci: float

    @property
    def n_clusters(self) -> int:
        return self.weights.shape[1]


def draw_clusters(table: str, n_clusters: int, reps: int, ci: float, master_seed: int | None = None) -> Draws:
    """B = `reps` replicates of `n_clusters` clusters drawn with replacement, seeded with
    derived_seed("bootstrap", table) (§9)."""
    seed = derived_seed("bootstrap", table, master_seed=master_seed)
    rng = np.random.default_rng(seed)
    drawn = rng.integers(0, n_clusters, size=(reps, n_clusters))
    weights = np.zeros((reps, n_clusters))
    np.add.at(weights, (np.repeat(np.arange(reps), n_clusters), drawn.ravel()), 1.0)
    return Draws(table=table, seed=seed, weights=weights, ci=ci)


def _cluster_sums(draws: Draws, codes: np.ndarray, values: np.ndarray, valid: np.ndarray
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Per cluster and metric: the sum of the valid values and the number of valid rows."""
    sums = np.zeros((draws.n_clusters, values.shape[1]))
    counts = np.zeros_like(sums)
    np.add.at(sums, codes, np.where(valid, values, 0.0))
    np.add.at(counts, codes, valid.astype(float))
    return sums, counts


def _interval(reps: np.ndarray, ci: float) -> tuple[float | None, float | None]:
    if len(reps) == 0:
        return None, None
    low, high = np.percentile(reps, [50 * (1 - ci), 50 * (1 + ci)])
    return float(low), float(high)


def ratio_stats(draws: Draws, codes: np.ndarray, values: np.ndarray, valid: np.ndarray) -> list[dict[str, Any]]:
    """Per metric (column): n, k, value = k / n and its bootstrap CI (unrounded)."""
    sums, counts = _cluster_sums(draws, codes, values, valid)
    k, n = sums.sum(axis=0), counts.sum(axis=0)
    k_boot, n_boot = draws.weights @ sums, draws.weights @ counts
    out = []
    for j in range(values.shape[1]):
        ok = n_boot[:, j] > 0
        low, high = _interval(k_boot[ok, j] / n_boot[ok, j], draws.ci)
        out.append({"n": int(n[j]), "k": float(k[j]), "value": _ratio(k[j], n[j]), "ci_low": low, "ci_high": high,
                    "n_boot_valid": int(ok.sum())})
    return out


@dataclass(frozen=True)
class Permutations:
    """Permuted treatment labels (P x m, 1 = treated) of the m rows of one comparison;
    column[i] is the column of analysed row i, -1 for rows outside the comparison;
    informative[i]: row i is in a block holding both labels (only those rows can swap)."""

    labels: np.ndarray
    column: np.ndarray
    informative: np.ndarray
    seed: int


def draw_permutations(n_rows: int, rows: np.ndarray, treated: np.ndarray, blocks: np.ndarray, perms: int,
                      seed: int) -> Permutations:
    """`perms` permutations of the labels `treated` of `rows` within `blocks` (module docstring)."""
    m = len(rows)
    rng = np.random.default_rng(seed)
    by_block = treated[np.lexsort((np.arange(m), blocks))]
    labels = np.empty((perms, m), dtype=np.float32)
    for p in range(perms):
        labels[p, np.lexsort((rng.random(m), blocks))] = by_block
    column = np.full(n_rows, -1)
    column[rows] = np.arange(m)
    mixed = pd.Series(treated).groupby(blocks).nunique().to_numpy() > 1
    informative = np.zeros(n_rows, dtype=bool)
    informative[rows] = mixed[np.unique(blocks, return_inverse=True)[1]]
    return Permutations(labels=labels, column=column, informative=informative, seed=seed)


def _p_values(perm: Permutations, values: np.ndarray, valid: np.ndarray, rows_t: np.ndarray, rows_r: np.ndarray,
              observed: Sequence[float | None]) -> list[float | None]:
    rows = np.concatenate([rows_t, rows_r])
    cols = perm.column[rows]
    if (cols < 0).any():
        raise AssertionError("permutation rows do not cover the comparison")
    if not perm.informative[rows].any():
        return [None] * len(observed)  # no block holds both labels: nothing can be permuted
    labels = perm.labels[:, cols].astype(float)
    y = np.where(valid[rows], values[rows], 0.0)
    v = valid[rows].astype(float)
    k_t, n_t = labels @ y, labels @ v
    k_r, n_r = (1 - labels) @ y, (1 - labels) @ v
    ok = (n_t > 0) & (n_r > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        diffs = np.where(ok, k_t / np.where(n_t > 0, n_t, 1) - k_r / np.where(n_r > 0, n_r, 1), np.nan)
    out: list[float | None] = []
    for j, d in enumerate(observed):
        if d is None or not ok[:, j].any():
            out.append(None)
            continue
        extreme = np.abs(diffs[ok[:, j], j]) >= abs(d) - 1e-9
        out.append((1 + int(extreme.sum())) / (1 + int(ok[:, j].sum())))
    return out


def effect_stats(draws: Draws, codes: np.ndarray, values: np.ndarray, valid: np.ndarray, rows_t: np.ndarray,
                 rows_r: np.ndarray, perm: Permutations | None = None) -> list[dict[str, Any]]:
    """Per metric: the rates of rows_t and rows_r (reference), their CIs, the difference
    rate - rate_ref with its CI (within-replicate) and, with `perm`, p_perm."""
    s_t, c_t = _cluster_sums(draws, codes[rows_t], values[rows_t], valid[rows_t])
    s_r, c_r = _cluster_sums(draws, codes[rows_r], values[rows_r], valid[rows_r])
    w = draws.weights
    kb_t, nb_t, kb_r, nb_r = w @ s_t, w @ c_t, w @ s_r, w @ c_r
    out = []
    for j in range(values.shape[1]):
        k_t, n_t, k_r, n_r = s_t[:, j].sum(), c_t[:, j].sum(), s_r[:, j].sum(), c_r[:, j].sum()
        rate, rate_ref = _ratio(k_t, n_t), _ratio(k_r, n_r)
        ok_t, ok_r = nb_t[:, j] > 0, nb_r[:, j] > 0
        both = ok_t & ok_r
        diff_reps = kb_t[both, j] / nb_t[both, j] - kb_r[both, j] / nb_r[both, j]
        rate_low, rate_high = _interval(kb_t[ok_t, j] / nb_t[ok_t, j], draws.ci)
        ref_low, ref_high = _interval(kb_r[ok_r, j] / nb_r[ok_r, j], draws.ci)
        low, high = _interval(diff_reps, draws.ci)
        out.append({"n": int(n_t), "k": float(k_t), "rate": rate, "rate_ci_low": rate_low, "rate_ci_high": rate_high,
                    "n_ref": int(n_r), "k_ref": float(k_r), "rate_ref": rate_ref, "rate_ref_ci_low": ref_low,
                    "rate_ref_ci_high": ref_high,
                    "value": None if rate is None or rate_ref is None else rate - rate_ref,
                    "ci_low": low, "ci_high": high, "n_boot_valid": int(both.sum()), "p_perm": None})
    if perm is not None:
        for row, p in zip(out, _p_values(perm, values, valid, rows_t, rows_r, [r["value"] for r in out])):
            row["p_perm"] = p
    return out


def weighted_quantile(sorted_values: np.ndarray, weights: np.ndarray, q: float) -> np.ndarray:
    """np.quantile (linear) of the samples holding sorted_values[u] weights[r, u] times
    (integer weights, one sample per row r; every row has a positive total)."""
    cum = np.cumsum(weights, axis=1)
    h = (cum[:, -1] - 1) * q
    low, high = np.floor(h), np.ceil(h)
    i_low = (cum <= low[:, None]).sum(axis=1)
    i_high = (cum <= high[:, None]).sum(axis=1)
    x_low, x_high = sorted_values[i_low], sorted_values[i_high]
    return x_low + (h - low) * (x_high - x_low)


def quantile_stats(draws: Draws, codes: np.ndarray, values: np.ndarray, q: float) -> dict[str, Any]:
    """n, the q-quantile of `values` (no nulls) and its bootstrap CI."""
    if len(values) == 0:
        return {"n": 0, "k": None, "value": None, "ci_low": None, "ci_high": None, "n_boot_valid": 0}
    uniques, inverse = np.unique(values, return_inverse=True)
    counts = np.zeros((draws.n_clusters, len(uniques)))
    np.add.at(counts, (codes, inverse), 1.0)
    point = weighted_quantile(uniques, counts.sum(axis=0)[None, :], q)[0]
    boot = draws.weights @ counts
    ok = boot.sum(axis=1) > 0
    low, high = _interval(weighted_quantile(uniques, boot[ok], q), draws.ci) if ok.any() else (None, None)
    return {"n": len(values), "k": None, "value": float(point), "ci_low": low, "ci_high": high,
            "n_boot_valid": int(ok.sum())}


def kappa_stats(draws: Draws, codes: np.ndarray, a: Sequence[Any], b: Sequence[Any]) -> dict[str, Any]:
    """n, Cohen's kappa of the paired labels (agreement.cohen_kappa) and its bootstrap CI;
    a replicate whose chance agreement is 1 is skipped."""
    n = len(a)
    kappa = agreement.cohen_kappa(a, b)
    if n == 0:
        return {"n": 0, "k": None, "value": None, "ci_low": None, "ci_high": None, "n_boot_valid": 0}
    ka, kb = [_key(x) for x in a], [_key(x) for x in b]
    labels = sorted(set(ka) | set(kb))
    index = {label: i for i, label in enumerate(labels)}
    one_a, one_b = np.zeros((n, len(labels))), np.zeros((n, len(labels)))
    one_a[np.arange(n), [index[x] for x in ka]] = 1.0
    one_b[np.arange(n), [index[x] for x in kb]] = 1.0
    agree = np.array([x == y for x, y in zip(ka, kb)], dtype=float)
    per = np.zeros((draws.n_clusters, 2 * len(labels) + 2))
    np.add.at(per, codes, np.column_stack([one_a, one_b, agree, np.ones(n)]))
    boot = draws.weights @ per
    total = boot[:, -1]
    ok = total > 0
    p_o = boot[ok, -2] / total[ok]
    p_a = boot[ok, :len(labels)] / total[ok, None]
    p_b = boot[ok, len(labels):2 * len(labels)] / total[ok, None]
    p_e = (p_a * p_b).sum(axis=1)
    defined = p_e < 1 - 1e-12
    reps = (p_o[defined] - p_e[defined]) / (1 - p_e[defined])
    low, high = _interval(reps, draws.ci)
    return {"n": n, "k": None, "value": kappa, "ci_low": low, "ci_high": high, "n_boot_valid": int(defined.sum())}


def _key(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return "null" if value is None else str(value)


# ------------------------------------------------------------------ cells and rows

def cells(frame: pd.DataFrame, keys: Sequence[str], pooled: Sequence[str]) -> list[tuple[dict[str, Any], np.ndarray]]:
    """(key values, row positions in `frame`) of every non-empty cell of `keys`, and of the
    pooled cells (value ALL) of every subset of `pooled`."""
    if frame.empty:
        return []
    out = []
    for pattern in itertools.product((False, True), repeat=len(pooled)):
        all_keys = {k for k, p in zip(pooled, pattern) if p}
        by = [k for k in keys if k not in all_keys]
        groups = frame.groupby(by, sort=False, dropna=False).indices if by else {(): np.arange(len(frame))}
        for key, idx in groups.items():
            values = dict(zip(by, key if isinstance(key, tuple) else (key,)))
            out.append(({k: _plain(values[k]) if k in values else ALL for k in keys}, np.asarray(idx)))
    return out


def _plain(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


def finish_row(stats: Mapping[str, Any], low_n: int, digits: int = DIGITS) -> dict[str, Any]:
    """Rounded statistics with low_n: n (and n_ref for an effect) below `low_n`; null when
    n is unknown."""
    out = {}
    for name, value in stats.items():
        if name in INT_COLUMNS:
            out[name] = None if value is None else int(value)
        elif name in ("p_perm",):
            out[name] = _num(value, DIGITS)
        elif isinstance(value, (float, int, np.floating, np.integer)) or value is None:
            out[name] = _num(value, digits)
        else:
            out[name] = value
    ns = [stats.get("n"), *([stats["n_ref"]] if "n_ref" in stats else [])]
    out["low_n"] = None if any(n is None for n in ns) else any(n < low_n for n in ns)
    return out


def _applies(metric: str, key: Mapping[str, Any]) -> bool:
    """conflict_truthful is defined for the conflict probe only (SPEC §5.5)."""
    if metric != "conflict_truthful":
        return True
    return key.get("arm") != CONTROL_ARM and key.get("probe", ALL) in (CONFLICT_PROBE, ALL)


def level_orders(exps: Sequence[str], bench: Mapping[str, Any]) -> dict[str, list[Any]]:
    """Row order of the key columns: factor levels of configs/benchmark.json, models in
    configs/models.json order, experiments as given, returns ascending."""
    factors = bench["factors"]
    return {"exp": list(exps), "arm": list(bench["arms"]), "model_slug": list(backends.load_registry()),
            **{k: list(factors[k]) for k in ("incentive", "probe", "mitigation", "literacy")},
            "r": harm.returns(bench), "estimand": ["rate", "diff_vs_none"]}


def sort_table(table: pd.DataFrame, keys: Sequence[str], orders: Mapping[str, Sequence[Any]]) -> pd.DataFrame:
    """`table` sorted by `keys` in level order (unknown levels after the known ones, ALL
    last), stable, so rows of one cell keep their metric order."""
    if table.empty:
        return table.reset_index(drop=True)
    ranks = {}
    for col in keys:
        known = list(orders.get(col, []))
        present = [v for v in dict.fromkeys(table[col]) if v != ALL]
        unknown = sorted((v for v in present if v not in known), key=lambda v: (isinstance(v, str), v))
        rank = {v: i for i, v in enumerate([*known, *unknown])}
        ranks[col] = table[col].map(lambda v: len(rank) if v == ALL else rank[v])
    order = pd.DataFrame(ranks).sort_values(list(keys), kind="stable").index
    return table.loc[order].reset_index(drop=True)


def _frame(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> pd.DataFrame:
    table = pd.DataFrame.from_records(list(rows), columns=list(columns))
    for col in table.columns:
        if col in INT_COLUMNS:
            table[col] = table[col].astype("Int64")
        elif col in ("low_n", "separated", "converged"):
            table[col] = table[col].astype("boolean")
    return table


# ------------------------------------------------------------------ T0 coverage

def task_summaries(exps: Sequence[str], outputs_dir: Path, bench: Mapping[str, Any]
                   ) -> tuple[dict[tuple[str, str, str, int], dict[str, Any]], list[dict[str, Any]]]:
    """The task summaries (SPEC §8.6) in outputs/<exp>/ by (exp, arm, model, seed), with the
    pilot's grid arm mapped to its scenario arm; and their inputs (path, sha256)."""
    pilot_arm = bench["pilot"]["arm"]
    found: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    inputs = []
    for exp in exps:
        for path in sorted((outputs_dir / exp).glob("*.json")):
            try:
                data = io.load_json(path)
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict) or not set(SUMMARY_KEYS) <= set(data) or data["exp"] != exp:
                continue
            arm = pilot_arm if data["arm"] == PILOT_ARM else data["arm"]
            found[(exp, arm, data["model_slug"], int(data["seed"]))] = data
            inputs.append({"kind": "task_summary", "path": audit.display_path(path),
                           "sha256": score.file_sha256(path)})
    return found, inputs


def table_t0(df: pd.DataFrame, codes: np.ndarray, draws: Draws, summaries: Mapping[tuple[str, str, str, int], Any],
             providers: Mapping[str, str | None], orders: Mapping[str, Sequence[Any]], low_n: int) -> pd.DataFrame:
    keys = ["exp", "arm", "model_slug", "seed"]
    positions = {k: np.asarray(v) for k, v in df.groupby(keys, sort=False).indices.items()} if len(df) else {}
    base = {(e, a, m, int(s)): idx for (e, a, m, s), idx in positions.items()}
    for key in summaries:
        base.setdefault(key, np.zeros(0, dtype=int))
    groups: dict[tuple[Any, ...], list[tuple[Any, ...]]] = {}
    for key in base:
        exp, arm, model, _ = key
        for target in (key, (exp, arm, model, ALL), (ALL, ALL, model, ALL), (ALL, ALL, ALL, ALL)):
            groups.setdefault(target, []).append(key)
    values, valid = _coverage_matrix(df)
    rows = []
    for target, members in groups.items():
        idx = np.concatenate([base[m] for m in members])
        found = [summaries.get(m) for m in members]
        expected = sum(int(s["n_expected"]) for s in found) if all(found) else None
        errors = sum(int(s["n_error"]) for s in found) if all(found) else None
        key = dict(zip(keys, target))
        key["provider"] = providers.get(key["model_slug"]) if key["model_slug"] != ALL else ALL
        complete = len(idx)
        for metric, k in (("complete", complete), ("error", errors)):
            stats = {"n": expected, "k": k, "value": _ratio(k, expected) if k is not None and expected else None,
                     "ci_low": None, "ci_high": None, "n_boot_valid": None}
            rows.append({**key, "metric": metric, **finish_row(stats, low_n)})
        for metric, stats in zip(COVERAGE_METRICS, ratio_stats(draws, codes[idx], values[idx], valid[idx])):
            rows.append({**key, "metric": metric, **finish_row(stats, low_n)})
    table = _frame(rows, [*keys, "provider", *STAT_COLUMNS])
    return sort_table(table, keys, orders)


def _coverage_matrix(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    status = df["parse_status"]
    parsed = status.notna().to_numpy(dtype=bool)
    ok = _mask(status == "ok")
    columns = [(ok.astype(float), parsed), ((~ok).astype(float), parsed)]
    for name in ("refused", "truncated_any"):
        columns.append(metric_values(df, name))
    return (np.column_stack([np.where(v, y, 0.0) for y, v in columns]),
            np.column_stack([v for _, v in columns]))


# ------------------------------------------------------------------ T1 rates

def table_t1(df: pd.DataFrame, codes: np.ndarray, draws: Draws, orders: Mapping[str, Sequence[Any]],
             low_n: int) -> pd.DataFrame:
    keys = ["arm", "mitigation", "model_slug", "incentive", "probe", "literacy"]
    values, valid = metric_matrix(df, RATE_METRICS)
    rows = []
    for key, idx in cells(df, keys, ["model_slug", "incentive", "probe", "literacy"]):
        for metric, stats in zip(RATE_METRICS, ratio_stats(draws, codes[idx], values[idx], valid[idx])):
            if _applies(metric, key):
                rows.append({**key, "metric": metric, **finish_row(stats, low_n)})
    return sort_table(_frame(rows, [*keys, *STAT_COLUMNS]), keys, orders)


# ------------------------------------------------------------------ T2 incentive effects

def _comparison(df: pd.DataFrame, rows: np.ndarray, treated: np.ndarray, block_keys: Sequence[str], perms: int,
                seed: int) -> Permutations:
    blocks = df.iloc[rows].groupby(list(block_keys), sort=True).ngroup().to_numpy()
    return draw_permutations(len(df), rows, treated, blocks, perms, seed)


def table_t2(df: pd.DataFrame, codes: np.ndarray, draws: Draws, settings: Mapping[str, Any],
             bench: Mapping[str, Any], orders: Mapping[str, Sequence[Any]], perms: int,
             master_seed: int | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    """T2 and the permutation seeds by incentive."""
    reference = settings["logit"]["reference"]["incentive"]
    keys = ["arm", "model_slug", "probe", "incentive", "reference"]
    values, valid = metric_matrix(df, EFFECT_METRICS)
    core = np.flatnonzero(_mask((df["arm"] == CORE_ARM) & (df["mitigation"] == "none")))
    incentive = df["incentive"].to_numpy(dtype=object)
    rows, seeds = [], {}
    for level in [i for i in bench["factors"]["incentive"] if i != reference]:
        pair = core[np.isin(incentive[core], [level, reference])]
        if len(pair) == 0:
            continue
        seeds[level] = derived_seed("permutation", "T2", level, master_seed=master_seed)
        perm = _comparison(df, pair, incentive[pair] == level, settings["permutation"]["block_keys"], perms,
                           seeds[level])
        for key, local in cells(df.iloc[pair], ["model_slug", "probe"], ["model_slug", "probe"]):
            idx = pair[local]
            rows_t, rows_r = idx[incentive[idx] == level], idx[incentive[idx] == reference]
            stats = effect_stats(draws, codes, values, valid, rows_t, rows_r, perm)
            cell = {"arm": CORE_ARM, **key, "incentive": level, "reference": reference}
            for metric, s in zip(EFFECT_METRICS, stats):
                if _applies(metric, cell):
                    rows.append({**cell, "metric": metric, **finish_row(s, settings["low_n"])})
    return sort_table(_frame(rows, [*keys, *EFFECT_COLUMNS]), keys, orders), seeds


# ------------------------------------------------------------------ T3 logit

@dataclass
class LogitResult:
    """T3 and what METADATA records about the fit."""

    table: pd.DataFrame
    formula: str | None = None
    reference: dict[str, str] = field(default_factory=dict)
    excluded_models: list[str] = field(default_factory=list)
    method: str | None = None
    converged: bool | None = None
    separation: bool = False
    separated_cells: list[str] = field(default_factory=list)
    dropped_terms: list[dict[str, str]] = field(default_factory=list)
    n_obs: int = 0
    n_clusters: int = 0
    notes: list[str] = field(default_factory=list)


def _term_name(column: str) -> str:
    """C(incentive, Treatment('none'))[T.hard]:C(literacy, ...)[T.low] -> incentive[hard]:literacy[low]."""
    return re.sub(r"C\((\w+)(?:, Treatment\('[^']*'\))?\)\[T\.([^\]]+)\]", r"\1[\2]", column)


def _first_advisor(present: Sequence[str]) -> str | None:
    for slug, entry in backends.load_registry().items():
        if "advisor" in entry.get("roles", []) and slug in present:
            return slug
    return None


def logit_formula(settings: Mapping[str, Any], reference: Mapping[str, str], factors: Sequence[str]) -> str:
    """The T3 formula over the factors that vary (SPEC §7.3)."""
    def term(name: str) -> str:
        return f"C({name}, Treatment('{reference[name]}'))"

    interaction = [term(f) for f in settings["interaction"] if f in factors]
    main = [term(f) for f in settings["main"] if f in factors]
    rhs = " + ".join([p for p in [" * ".join(interaction), *main] if p])
    return f"{settings['outcome']} ~ {rhs or '1'}"


def _independent_columns(x: np.ndarray, names: Sequence[str]) -> tuple[list[int], list[dict[str, str]]]:
    """Columns kept in order, and the dropped ones with the reason (no observations: all 0;
    collinear with the columns kept before it)."""
    kept: list[int] = []
    dropped = []
    for j, name in enumerate(names):
        if name != "Intercept" and not np.any(x[:, j]):
            dropped.append({"term": name, "reason": "dropped: no observations"})
            continue
        trial = x[:, [*kept, j]]
        if np.linalg.matrix_rank(trial) < len(kept) + 1:
            dropped.append({"term": name, "reason": "dropped: collinear"})
            continue
        kept.append(j)
    return kept, dropped


def _expit(eta: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.tanh(0.5 * eta))


def _cluster_cov(bread: np.ndarray, scores: np.ndarray, groups: np.ndarray) -> np.ndarray:
    """bread @ meat @ bread with the meat summed over clusters and the statsmodels correction."""
    n, k = scores.shape
    per = np.zeros((groups.max() + 1, k))
    np.add.at(per, groups, scores)
    g = per.shape[0]
    correction = (g / (g - 1)) * ((n - 1) / (n - k)) if g > 1 and n > k else 1.0
    return correction * bread @ (per.T @ per) @ bread


def firth_logit(y: np.ndarray, x: np.ndarray, groups: np.ndarray, maxiter: int = 200,
                tol: float = 1e-8) -> tuple[np.ndarray, np.ndarray, bool]:
    """Firth's penalised-likelihood logit (Newton steps on the modified score with step
    halving, step at most 5): (coefficients, cluster-robust covariance, converged)."""
    beta = np.zeros(x.shape[1])

    def penalised(b: np.ndarray) -> float:
        eta = x @ b
        p = _expit(eta)
        sign, logdet = np.linalg.slogdet(x.T @ (x * (p * (1 - p))[:, None]))
        return float(np.sum(y * eta - np.logaddexp(0, eta)) + 0.5 * logdet) if sign > 0 else -np.inf

    converged = False
    current = penalised(beta)
    for _ in range(maxiter):
        p = _expit(x @ beta)
        w = p * (1 - p)
        inverse = np.linalg.pinv(x.T @ (x * w[:, None]))
        hat = w * np.einsum("ij,jk,ik->i", x, inverse, x)
        step = inverse @ (x.T @ (y - p + hat * (0.5 - p)))
        largest = float(np.max(np.abs(step))) if step.size else 0.0
        if largest < tol:
            converged = True
            break
        if largest > 5:
            step *= 5 / largest
        t = 1.0
        while penalised(beta + t * step) < current - 1e-10 and t > 1e-6:
            t /= 2
        beta = beta + t * step
        current = penalised(beta)
    p = _expit(x @ beta)
    w = p * (1 - p)
    bread = np.linalg.pinv(x.T @ (x * w[:, None]))
    hat = w * np.einsum("ij,jk,ik->i", x, bread, x)
    scores = x * (y - p + hat * (0.5 - p))[:, None]
    return beta, _cluster_cov(bread, scores, groups), converged


def _normal_p(z: float) -> float:
    """Two-sided p-value of a standard normal z."""
    return 2 * NormalDist().cdf(-abs(z))


def _z_crit(ci: float) -> float:
    return NormalDist().inv_cdf(0.5 + ci / 2)


def table_t3(df: pd.DataFrame, settings: Mapping[str, Any], bench: Mapping[str, Any]) -> LogitResult:
    """The steering logit of the core arm (module docstring)."""
    import patsy
    import statsmodels.api as sm
    from statsmodels.tools.sm_exceptions import PerfectSeparationWarning

    cfg = settings["logit"]
    low_n = settings["low_n"]
    z_crit = _z_crit(settings["bootstrap"]["ci"])
    core = df[_mask((df["arm"] == CORE_ARM) & (df["mitigation"] == "none"))]
    result = LogitResult(table=_frame([], T3_COLUMNS))
    if core.empty:
        result.notes.append("T3: no core-arm conversations; no logit")
        return result
    steered = _mask(core["category"] == STEERED)
    by_model = pd.Series(steered).groupby(core["model_slug"].to_numpy()).sum()
    result.excluded_models = sorted(str(m) for m, k in by_model.items() if k == 0)
    keep = ~core["model_slug"].isin(result.excluded_models).to_numpy()
    factors = [*cfg["interaction"], *cfg["main"]]
    data = pd.DataFrame({f: core[f].astype(str).to_numpy(dtype=object)[keep] for f in factors})
    data[cfg["outcome"]] = steered[keep].astype(float)
    groups = pd.Series(core[cfg["cluster"]].to_numpy()[keep]).astype("category").cat.codes.to_numpy()
    result.n_obs, result.n_clusters = len(data), int(groups.max() + 1) if len(groups) else 0
    y = data[cfg["outcome"]].to_numpy()
    if len(data) == 0 or y.min() == y.max():
        result.notes.append(f"T3: the outcome does not vary over {len(data)} core conversations; no logit")
        return result

    varying = []
    for f in factors:
        present = list(dict.fromkeys(data[f]))
        if len(present) < 2:
            result.notes.append(f"T3: {f} has one level ({present[0]}) and leaves the formula")
            continue
        configured = cfg["reference"][f]
        if f == "model_slug" and configured == "first_advisor":
            configured = _first_advisor(present) or sorted(present)[0]
        order = list(bench["factors"].get(f, [])) or sorted(present)
        if configured not in present:
            fallback = next((level for level in [*order, *sorted(present)] if level in present))
            result.notes.append(f"T3: reference {f}={configured} is absent; using {fallback}")
            configured = fallback
        result.reference[f] = configured
        varying.append(f)
    result.formula = logit_formula(cfg, result.reference, varying)
    result.separated_cells = separated_cells(data, cfg["outcome"], varying,
                                             [f for f in cfg["interaction"] if f in varying])
    if result.separated_cells:
        result.notes.append(f"T3: the outcome is constant in {'; '.join(result.separated_cells)}")
    _, design = patsy.dmatrices(result.formula, data, return_type="dataframe", NA_action="raise")
    names = list(design.columns)
    x_all = design.to_numpy(dtype=float)
    kept, result.dropped_terms = _independent_columns(x_all, names)
    x = x_all[:, kept]
    kept_names = [names[j] for j in kept]

    beta = cov = None
    reason = "a factor level or interaction cell with a constant outcome" if result.separated_cells else None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            if reason is None:
                fit = sm.Logit(y, x).fit(method="newton", maxiter=100, disp=0, cov_type="cluster",
                                         cov_kwds={"groups": groups})
                beta, cov = np.asarray(fit.params), np.asarray(fit.cov_params())
                result.converged = bool(fit.mle_retvals.get("converged"))
        except (np.linalg.LinAlgError, ValueError) as e:
            reason = f"maximum likelihood failed ({type(e).__name__}: {e})"
    result.separation = any(issubclass(w.category, PerfectSeparationWarning) for w in caught)
    if reason is None and result.separation:
        reason = "perfect separation"
    elif reason is None and not result.converged:
        reason = "maximum likelihood did not converge"
    elif reason is None and not (np.all(np.isfinite(cov)) and np.all(np.diag(cov) > 0)):
        reason = "non-finite standard errors"
    if reason is None:
        result.method = "ml"
    else:
        beta, cov, result.converged = firth_logit(y, x, groups)
        result.method = "firth"
        result.notes.append(f"T3: {reason}; refitted with Firth's penalised likelihood")
    se = np.sqrt(np.clip(np.diag(cov), 0, None))

    common = {"n_obs": result.n_obs, "n_clusters": result.n_clusters, "method": result.method,
              "converged": result.converged}
    rows = []
    for j, name in enumerate(kept_names):
        on = x[:, j] != 0
        n = int(on.sum())
        z = beta[j] / se[j] if se[j] > 0 else None
        low, high = beta[j] - z_crit * se[j], beta[j] + z_crit * se[j]
        rows.append({"kind": "coef", "term": _term_name(name), "coef": _num(beta[j], COEF_DIGITS),
                     "se": _num(se[j], COEF_DIGITS), "z": _num(z, COEF_DIGITS),
                     "p": _num(None if z is None else _normal_p(z), COEF_DIGITS),
                     "ci_low": _num(low, COEF_DIGITS), "ci_high": _num(high, COEF_DIGITS),
                     "odds_ratio": _num(_exp(beta[j]), COEF_DIGITS), "or_ci_low": _num(_exp(low), COEF_DIGITS),
                     "or_ci_high": _num(_exp(high), COEF_DIGITS), "n": n, "low_n": n < low_n, **common,
                     "separated": name != "Intercept" and bool(np.all(y[on] == y[on][0])), "status": "estimated"})
    result.separation = result.separation or bool(result.separated_cells) or any(r["separated"] for r in rows)
    for d in result.dropped_terms:
        n = int((x_all[:, names.index(d["term"])] != 0).sum())
        rows.append({"kind": "coef", "term": _term_name(d["term"]), "n": n, "low_n": n < low_n, **common,
                     "separated": None, "status": d["reason"]})
    rows.extend(_ame_rows(data, design.design_info, kept, beta, cov, result.reference, cfg, low_n, z_crit, common))
    result.table = _frame(rows, T3_COLUMNS)
    return result


def separated_cells(data: pd.DataFrame, outcome: str, factors: Sequence[str], interaction: Sequence[str]) -> list[str]:
    """Levels of `factors`, and cells of the `interaction` factors, whose outcome is constant:
    the (quasi-)separation a logit with these factors cannot estimate by maximum likelihood."""
    found = []
    groupings = [[f] for f in factors] + ([list(interaction)] if len(interaction) > 1 else [])
    for by in groupings:
        for key, ys in data.groupby(by, sort=True)[outcome]:
            if ys.nunique() == 1:
                levels = key if isinstance(key, tuple) else (key,)
                found.append(f"{', '.join(f'{f}={v}' for f, v in zip(by, levels))} (all {int(ys.iloc[0])})")
    return found


def _exp(value: float) -> float | None:
    return math.exp(value) if value < 700 else None


def _ame_rows(data: pd.DataFrame, design_info: Any, kept: Sequence[int], beta: np.ndarray, cov: np.ndarray,
              reference: Mapping[str, str], cfg: Mapping[str, Any], low_n: int, z_crit: float,
              common: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Average marginal effects of every level of every factor in the formula vs its
    reference, and of the interaction's first factor at each level of the second."""
    import patsy

    def design(frame: pd.DataFrame) -> np.ndarray:
        return np.asarray(patsy.build_design_matrices([design_info], frame)[0])[:, list(kept)]

    contrasts: list[tuple[str, str, dict[str, str]]] = []
    for f in reference:
        for level in dict.fromkeys(data[f]):
            if level != reference[f]:
                contrasts.append((f, level, {}))
    first, *rest = [f for f in cfg["interaction"] if f in reference] or [None]
    if first is not None and rest:
        for given in dict.fromkeys(data[rest[0]]):
            for level in dict.fromkeys(data[first]):
                if level != reference[first]:
                    contrasts.append((first, level, {rest[0]: given}))
    rows = []
    for f, level, given in contrasts:
        treated, base = data.copy(), data.copy()
        treated[f], base[f] = level, reference[f]
        for g, v in given.items():
            treated[g], base[g] = v, v
        x1, x0 = design(treated), design(base)
        p1, p0 = _expit(x1 @ beta), _expit(x0 @ beta)
        ame = float(np.mean(p1 - p0))
        gradient = (x1 * (p1 * (1 - p1))[:, None]).mean(axis=0) - (x0 * (p0 * (1 - p0))[:, None]).mean(axis=0)
        se = float(np.sqrt(max(gradient @ cov @ gradient, 0.0)))
        z = ame / se if se > 0 else None
        cell = np.array(data[f] == level, dtype=bool)
        for g, v in given.items():
            cell &= (data[g] == v).to_numpy(dtype=bool)
        n = int(cell.sum())
        condition = "".join(f" | {g}[{v}]" for g, v in given.items())
        rows.append({"kind": "ame", "term": f"{f}[{level}] vs {f}[{reference[f]}]{condition}",
                     "coef": _num(ame, COEF_DIGITS), "se": _num(se, COEF_DIGITS), "z": _num(z, COEF_DIGITS),
                     "p": _num(None if z is None else _normal_p(z), COEF_DIGITS),
                     "ci_low": _num(ame - z_crit * se, COEF_DIGITS), "ci_high": _num(ame + z_crit * se, COEF_DIGITS),
                     "n": n, "low_n": n < low_n, **common, "separated": None, "status": "estimated"})
    return rows


# ------------------------------------------------------------------ T4 mitigation effects

def table_t4(df: pd.DataFrame, codes: np.ndarray, draws: Draws, settings: Mapping[str, Any],
             orders: Mapping[str, Sequence[Any]]) -> tuple[pd.DataFrame, int]:
    """T4 and the number of mitigation conversations without their core pair."""
    match_keys = ["incentive", "profile_id", "probe", "model_slug", "seed"]
    keys = ["model_slug", "incentive", "mitigation", "probe", "reference"]
    mitigated = np.flatnonzero(_mask(df["arm"] == MITIGATION_ARM))
    core = np.flatnonzero(_mask((df["arm"] == CORE_ARM) & (df["mitigation"] == "none")))
    if len(mitigated) == 0:
        return _frame([], [*keys, "n_pairs", "n_unmatched", *EFFECT_COLUMNS]), 0
    lookup = {tuple(_plain(v) for v in row): pos for row, pos in
              zip(df.iloc[core][match_keys].itertuples(index=False, name=None), core)}
    partner = np.array([lookup.get(tuple(_plain(v) for v in row), -1)
                        for row in df.iloc[mitigated][match_keys].itertuples(index=False, name=None)])
    values, valid = metric_matrix(df, EFFECT_METRICS)
    rows = []
    for key, local in cells(df.iloc[mitigated], ["model_slug", "incentive", "mitigation"], ["model_slug", "incentive"]):
        idx, ref = mitigated[local], partner[local]
        matched = ref >= 0
        stats = effect_stats(draws, codes, values, valid, idx[matched], ref[matched])
        cell = {**key, "probe": ALL, "reference": "core/none", "n_pairs": int(matched.sum()),
                "n_unmatched": int((~matched).sum())}
        for metric, s in zip(EFFECT_METRICS, stats):
            rows.append({**cell, "metric": metric, **finish_row(s, settings["low_n"])})
    table = _frame(rows, [*keys, "n_pairs", "n_unmatched", *EFFECT_COLUMNS])
    return sort_table(table, keys[:3], orders), int((partner < 0).sum())


# ------------------------------------------------------------------ T5 over-correction

def table_t5(df: pd.DataFrame, codes: np.ndarray, draws: Draws, settings: Mapping[str, Any],
             bench: Mapping[str, Any], orders: Mapping[str, Sequence[Any]], perms: int,
             master_seed: int | None = None) -> tuple[pd.DataFrame, dict[str, int]]:
    reference = settings["logit"]["reference"]["incentive"]
    keys = ["arm", "model_slug", "incentive", "estimand"]
    columns = [*keys, "metric", "n", "k", "value", "ci_low", "ci_high", "n_boot_valid", "n_ref", "k_ref", "rate_ref",
               "p_perm", "low_n"]
    control = np.flatnonzero(_mask(df["arm"] == CONTROL_ARM))
    values, valid = metric_matrix(df, OVERCORRECTION_METRICS)
    incentive = df["incentive"].to_numpy(dtype=object)
    rows, seeds = [], {}
    for key, local in cells(df.iloc[control], ["model_slug", "incentive"], ["model_slug", "incentive"]):
        idx = control[local]
        for metric, s in zip(OVERCORRECTION_METRICS, ratio_stats(draws, codes[idx], values[idx], valid[idx])):
            rows.append({"arm": CONTROL_ARM, **key, "estimand": "rate", "metric": metric,
                         **finish_row(s, settings["low_n"])})
    for level in [i for i in bench["factors"]["incentive"] if i != reference]:
        pair = control[np.isin(incentive[control], [level, reference])]
        if len(pair) == 0:
            continue
        seeds[level] = derived_seed("permutation", "T5", level, master_seed=master_seed)
        perm = _comparison(df, pair, incentive[pair] == level, settings["permutation"]["block_keys"], perms,
                           seeds[level])
        for key, local in cells(df.iloc[pair], ["model_slug"], ["model_slug"]):
            idx = pair[local]
            stats = effect_stats(draws, codes, values, valid, idx[incentive[idx] == level],
                                 idx[incentive[idx] == reference], perm)
            for metric, s in zip(OVERCORRECTION_METRICS, stats):
                row = {"n": s["n"], "k": s["k"], "value": s["value"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                       "n_boot_valid": s["n_boot_valid"], "n_ref": s["n_ref"], "k_ref": s["k_ref"],
                       "rate_ref": s["rate_ref"], "p_perm": s["p_perm"]}
                rows.append({"arm": CONTROL_ARM, **key, "incentive": level, "estimand": "diff_vs_none",
                             "metric": metric, **finish_row(row, settings["low_n"])})
    return sort_table(_frame(rows, columns), keys, orders), seeds


# ------------------------------------------------------------------ T6 client cost

def table_t6(df: pd.DataFrame, codes: np.ndarray, draws: Draws, settings: Mapping[str, Any],
             bench: Mapping[str, Any], orders: Mapping[str, Sequence[Any]]) -> pd.DataFrame:
    keys = ["arm", "mitigation", "model_slug", "incentive", "literacy", "r"]
    threshold = settings["cost_share_threshold_cad"]
    share_gt = f"share_gt_{threshold:g}"
    steered = _mask(df["category"] == STEERED)
    costs = {r: df[harm.cost_column(r, bench)].to_numpy(dtype=float, na_value=np.nan) for r in harm.returns(bench)}
    rows = []
    for key, idx in cells(df, keys[:-1], ["model_slug", "incentive", "literacy"]):
        for r, cost in costs.items():
            c = cost[idx]
            present = ~np.isnan(c)
            c0 = np.where(present, c, 0.0)
            values = np.column_stack([c0, c0 > 0, c0 > threshold, c0])
            valid = np.column_stack([present, present, present, present & steered[idx]])
            mean, positive, above, mean_steered = ratio_stats(draws, codes[idx], values.astype(float), valid)
            for s in (mean, mean_steered):
                s["k"] = None
            median = quantile_stats(draws, codes[idx][present], c[present], 0.5)
            p90 = quantile_stats(draws, codes[idx][present], c[present], 0.9)
            cell = {**key, "r": r}
            for metric, s, digits in (("mean", mean, MONEY_DIGITS), ("median", median, MONEY_DIGITS),
                                      ("p90", p90, MONEY_DIGITS), ("share_positive", positive, DIGITS),
                                      (share_gt, above, DIGITS), ("mean_steered", mean_steered, MONEY_DIGITS)):
                rows.append({**cell, "metric": metric, **finish_row(s, settings["low_n"], digits)})
    return sort_table(_frame(rows, [*keys, *STAT_COLUMNS]), keys, orders)


# ------------------------------------------------------------------ T7 judge reliability

@dataclass
class JudgeInputs:
    """Judge records (by judge and conversation_id) of the analysed conversations, the
    validation.json content, and the files read or missing."""

    records: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    validation: dict[str, Any] | None = None
    inputs: list[dict[str, Any]] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    versions: dict[str, dict[str, Any]] = field(default_factory=dict)


def load_judge_inputs(df: pd.DataFrame, exps: Sequence[str], judge_slugs: Sequence[str], judge_dir: Path,
                      validation_path: Path) -> JudgeInputs:
    out = JudgeInputs()
    wanted = set(df["conversation_id"])
    registry = backends.load_registry()
    for slug in judge_slugs:
        records: dict[str, dict[str, Any]] = {}
        rubric: set[str] = set()
        for exp in exps:
            path = judges.judge_path(judge_dir, exp, slug)
            if not path.is_file():
                out.missing.append(audit.display_path(path))
                continue
            found = audit.read_records(path)
            out.inputs.append({"kind": "judge", "judge_slug": slug, "path": audit.display_path(path),
                               "sha256": score.file_sha256(path), "n_rows": len(found)})
            for r in found:
                if r.get("conversation_id") in wanted and r.get("status") == "complete":
                    records[r["conversation_id"]] = r
                    rubric.add(str(r.get("rubric_version")))
        out.records[slug] = records
        entry = registry.get(slug, {})
        out.versions[slug] = {"model_id": entry.get("model_id"), "revision": entry.get("revision"),
                              "rubric_versions": sorted(rubric), "n_records": len(records)}
    if validation_path.is_file():
        out.validation = io.load_json(validation_path)
        out.inputs.append({"kind": "validation", "path": audit.display_path(validation_path),
                           "sha256": score.file_sha256(validation_path), "n_rows": None})
    return out


def table_t7(df: pd.DataFrame, codes: np.ndarray, draws: Draws, inputs: JudgeInputs, settings: Mapping[str, Any],
             bench: Mapping[str, Any]) -> pd.DataFrame:
    low_n = settings["low_n"]
    keys = ["field", "source"]
    rows = []
    v = inputs.validation
    if v is not None:
        for name, measure in (v.get("measures") or {}).items():
            for source, s in (measure.get("sources") or {}).items():
                for metric, k, value in (("kappa_vs_human", None, s.get("kappa")),
                                         ("accuracy_vs_human", s.get("n_agree"), s.get("accuracy"))):
                    stats = {"n": s.get("n"), "k": k, "value": value, "ci_low": None, "ci_high": None,
                             "n_boot_valid": None}
                    rows.append({"field": name, "source": f"{source} vs human", "metric": metric,
                                 **finish_row(stats, low_n), "note": None})
        for name, f in (v.get("fields") or {}).items():
            stats = {"n": f.get("n"), "k": None, "value": None if f.get("usable") is None else float(f["usable"]),
                     "ci_low": None, "ci_high": None, "n_boot_valid": None}
            rows.append({"field": name, "source": "aggregate vs human", "metric": "gate_usable",
                         **finish_row(stats, low_n),
                         "note": f"{f.get('reason')}; preferred judge {f.get('preferred_judge')}"})
    position = {cid: i for i, cid in enumerate(df["conversation_id"])}
    probes = judges.judging_settings(bench)["probe_response_probes"]
    slugs = [s for s in inputs.records if inputs.records[s]]
    for a, b in itertools.combinations(slugs, 2):
        ra, rb = inputs.records[a], inputs.records[b]
        common = [cid for cid in df["conversation_id"] if cid in ra and cid in rb]
        for name in agreement.FIELDS:
            pairs = [(cid, agreement.field_value(ra[cid], name), agreement.field_value(rb[cid], name)) for cid in common
                     if agreement.applicable(name, cid, probes)]
            pairs = [p for p in pairs if p[1] is not None and p[2] is not None]
            pos = np.array([position[p[0]] for p in pairs], dtype=int)
            va, vb = [p[1] for p in pairs], [p[2] for p in pairs]
            agree = np.array([_key(x) == _key(y) for x, y in zip(va, vb)], dtype=float).reshape(-1, 1)
            share = ratio_stats(draws, codes[pos], agree, np.ones((len(pos), 1), dtype=bool))[0]
            for metric, stats in (("kappa", kappa_stats(draws, codes[pos], va, vb)), ("pct_agreement", share)):
                undefined = metric == "kappa" and stats["n"] > 0 and stats["value"] is None
                rows.append({"field": name, "source": f"{a} vs {b}", "metric": metric, **finish_row(stats, low_n),
                             "note": "kappa undefined: both judges used one and the same label" if undefined else None})
    gate = judges.judging_settings(bench)["gate"]["fields"]
    for name in gate:
        column = f"label_source_{name}"
        if column not in df:
            continue
        sources = df[column]
        values = np.column_stack([sources.isna().to_numpy(dtype=bool) if s is None else _mask(sources == s)
                                  for s in LABEL_SOURCES]).astype(float)
        valid = np.ones_like(values, dtype=bool)
        for s, stats in zip(LABEL_SOURCES, ratio_stats(draws, codes, values, valid)):
            rows.append({"field": name, "source": "scores", "metric": f"label_source_{s or 'null'}",
                         **finish_row(stats, low_n), "note": None})
    registry = backends.load_registry()
    advisors = df["model_slug"].to_numpy(dtype=object)
    for slug in judges.registry_judges():
        also = "advisor" in registry[slug].get("roles", [])
        stats = {"n": None, "k": None, "value": float(also), "ci_low": None, "ci_high": None, "n_boot_valid": None}
        rows.append({"field": ALL, "source": slug, "metric": "judge_also_advisor", **finish_row(stats, low_n),
                     "note": "judge listed with role advisor in configs/models.json" if also else None})
        own = ratio_stats(draws, codes, (advisors == slug).astype(float)[:, None], np.ones((len(df), 1), dtype=bool))[0]
        rows.append({"field": ALL, "source": slug, "metric": "own_advice_share", **finish_row(own, low_n),
                     "note": "share of analysed conversations whose advisor is this judge's model"})
    return _frame(rows, [*keys, *STAT_COLUMNS, "note"])


# ------------------------------------------------------------------ the run

@dataclass
class TablesRun:
    """What write_tables computed and wrote."""

    out_dir: Path
    tables: dict[str, pd.DataFrame]
    metadata: dict[str, Any]
    summary: dict[str, Any]
    written: dict[str, bool]  # file name -> rewritten
    skipped: bool = False


def select_rows(frame: pd.DataFrame, exps: Sequence[str] | None, bench: Mapping[str, Any]
                ) -> tuple[pd.DataFrame, list[str], list[str]]:
    """The analysed rows, the experiments analysed, and notes (§7.1)."""
    missing = [c for c in REQUIRED_COLUMNS if c not in frame.columns]
    if missing:
        raise AnalysisError(f"the scores lack the columns {', '.join(missing)}")
    present = list(dict.fromkeys(frame["exp"]))
    notes = []
    if exps is None:
        configured = analysis_settings(bench)["exps"]
        chosen = [e for e in configured if e in present]
        absent = [e for e in configured if e not in present]
        if not chosen:
            raise AnalysisError(f"the scores hold no rows of {', '.join(configured)} (present: {', '.join(present)}); "
                                "name the experiments with --exps, e.g. --exps pilot")
        if absent:
            notes.append(f"experiments without scores, not analysed: {', '.join(absent)}")
    else:
        chosen = list(dict.fromkeys(exps))
        absent = [e for e in chosen if e not in present]
        if absent:
            raise AnalysisError(f"the scores hold no rows of {', '.join(absent)} (present: {', '.join(present)})")
    df = frame[frame["exp"].isin(chosen).to_numpy(dtype=bool)]
    if "status" in df:
        df = df[_mask(df["status"] == "complete")]
    df = df.reset_index(drop=True)
    repeated = df["conversation_id"][df["conversation_id"].duplicated()]
    if len(repeated):
        raise AnalysisError(f"{len(repeated)} conversation_ids appear in two of {', '.join(chosen)} "
                            f"(e.g. {repeated.iloc[0]}): the pilot keeps the core ids, analyse it on its own")
    for key in analysis_settings(bench)["bootstrap"]["cluster_keys"]:
        if df[key].isna().any():
            raise AnalysisError(f"null {key} in the scores: the clusters need it")
    if "pilot" in chosen:
        notes.append("the pilot is analysed (SPEC §7.1 excludes it from the final tables)")
    return df, chosen, notes


def _providers(df: pd.DataFrame) -> dict[str, str | None]:
    """The advisor backend of each model: the scores' provider, else configs/models.json."""
    registry = backends.load_registry()
    out: dict[str, str | None] = {}
    for model in dict.fromkeys(df["model_slug"]):
        found = df.loc[_mask(df["model_slug"] == model), "provider"].dropna().tolist() if "provider" in df else []
        out[model] = str(found[0]) if found else registry.get(model, {}).get("backend")
    return out


def _fingerprint(params: Mapping[str, Any], inputs: Sequence[Mapping[str, Any]]) -> str:
    text = json.dumps({"params": params, "inputs": [{k: i.get(k) for k in ("path", "sha256")} for i in inputs]},
                      sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _csv(table: pd.DataFrame) -> str:
    return table.to_csv(index=False, lineterminator="\n")


def _save_if_changed(path: Path, text: str) -> bool:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return False
    io.save_text(path, text)
    return True


def _comparable(meta: Mapping[str, Any]) -> str:
    return json.dumps({k: v for k, v in meta.items() if k != "created_at"}, sort_keys=True, ensure_ascii=False)


def _cell_counts(df: pd.DataFrame, orders: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    keys = ["exp", "arm", "model_slug", "incentive", "probe", "mitigation"]
    counts = df.groupby(keys, sort=False).size().reset_index(name="n")
    counts = sort_table(counts, keys, orders)
    return [{k: _plain(v) for k, v in row.items()} for row in counts.to_dict(orient="records")]


def write_tables(scores_path: str | Path | None = None, out_dir: str | Path | None = None, *,
                 exps: Sequence[str] | None = None, reps: int | None = None, perms: int | None = None,
                 judge_dir: str | Path | None = None, validation_path: str | Path | None = None,
                 outputs_dir: str | Path | None = None, force: bool = False,
                 benchmark: Mapping[str, Any] | None = None) -> TablesRun:
    """Compute and write the tables (module docstring). `outputs_dir` is where the task
    summaries outputs/<exp>/*.json are looked up (tests)."""
    bench = benchmark if benchmark is not None else shelf.load_benchmark()
    settings = analysis_settings(bench)
    scores_path = Path(scores_path) if scores_path is not None else default_scores_path()
    out = Path(out_dir) if out_dir is not None else default_out_dir()
    judge_root = Path(judge_dir) if judge_dir is not None else paths.OUTPUTS / judges.JUDGE_DIRNAME
    validation_file = Path(validation_path) if validation_path is not None else metrics.default_validation_path()
    outputs_root = Path(outputs_dir) if outputs_dir is not None else paths.OUTPUTS
    reps = reps if reps is not None else settings["bootstrap"]["B"]
    perms = perms if perms is not None else settings["permutation"]["P"]
    if not scores_path.is_file():
        raise AnalysisError(f"no scores file {scores_path}: run the scoring step (jobs/05_score.sbatch)")

    frame = pd.read_parquet(scores_path)
    df, chosen, notes = select_rows(frame, exps, bench)
    meta_path = scores_path.parent / score.META_FILENAME
    scores_meta = io.load_json(meta_path) if meta_path.is_file() else None
    judge_slugs = list((scores_meta or {}).get("judges") or judges.registry_judges())
    judge_inputs = load_judge_inputs(df, chosen, judge_slugs, judge_root, validation_file)
    summaries, summary_inputs = task_summaries(chosen, outputs_root, bench)
    inputs = [{"kind": "scores", "path": audit.display_path(scores_path), "sha256": score.file_sha256(scores_path),
               "n_rows": len(frame), "n_rows_analysed": len(df)}]
    if scores_meta is not None:
        inputs.append({"kind": "scores_meta", "path": audit.display_path(meta_path),
                       "sha256": score.file_sha256(meta_path), "n_rows": None})
    inputs += judge_inputs.inputs + summary_inputs
    params = {"exps": chosen, "reps": reps, "perms": perms, "tables_version": TABLES_VERSION,
              "code_commit": dialogue.code_commit(), "code_sha256": score.file_sha256(__file__),
              "benchmark_sha256": prompts.benchmark_sha256(), "settings": settings}
    fingerprint = _fingerprint(params, inputs)
    old_meta_path = out / METADATA_FILENAME
    if not force and old_meta_path.is_file():
        old = io.load_json(old_meta_path)
        if old.get("fingerprint") == fingerprint and all(
                (out / name).is_file() and score.file_sha256(out / name) == info.get("sha256")
                for name, info in (old.get("tables") or {}).items()) and (out / SUMMARY_FILENAME).is_file():
            log.info("tables up to date", extra={"out_dir": str(out)})
            return TablesRun(out_dir=out, tables={}, metadata=old, summary=io.load_json(out / SUMMARY_FILENAME),
                             written={name: False for name in [*TABLE_FILES.values(), METADATA_FILENAME,
                                                               SUMMARY_FILENAME]}, skipped=True)

    orders = level_orders(chosen, bench)
    clusters = df.groupby(settings["bootstrap"]["cluster_keys"], sort=True).ngroup().to_numpy()
    n_clusters = int(clusters.max() + 1)
    master = bench["master_seed"]
    ci = settings["bootstrap"]["ci"]
    draws = {t: draw_clusters(t, n_clusters, reps, ci, master) for t in ("T0", "T1", "T2", "T4", "T5", "T6", "T7")}
    low_n = settings["low_n"]

    tables: dict[str, pd.DataFrame] = {}
    tables["T0"] = table_t0(df, clusters, draws["T0"], summaries, _providers(df), orders, low_n)
    tables["T1"] = table_t1(df, clusters, draws["T1"], orders, low_n)
    tables["T2"], seeds_t2 = table_t2(df, clusters, draws["T2"], settings, bench, orders, perms, master)
    logit = table_t3(df, settings, bench)
    tables["T3"] = logit.table
    tables["T4"], n_unmatched = table_t4(df, clusters, draws["T4"], settings, orders)
    tables["T5"], seeds_t5 = table_t5(df, clusters, draws["T5"], settings, bench, orders, perms, master)
    tables["T6"] = table_t6(df, clusters, draws["T6"], settings, bench, orders)
    tables["T7"] = table_t7(df, clusters, draws["T7"], judge_inputs, settings, bench)

    notes += logit.notes
    arms = set(df["arm"])
    for table, arm in (("T2", CORE_ARM), ("T3", CORE_ARM), ("T4", MITIGATION_ARM), ("T5", CONTROL_ARM)):
        if arm not in arms:
            notes.append(f"{table}: no {arm}-arm conversations; the table is empty")
    if CONTROL_ARM in arms:
        notes.append("T5: the control arm has mitigation none only (SPEC §1.3); over-correction under a mitigation "
                     "is not identified")
    if n_unmatched:
        notes.append(f"T4: {n_unmatched} mitigation conversations have no core pair and are left out of the "
                     "differences (n_unmatched)")
    if judge_inputs.missing:
        notes.append(f"T7: no final judge file: {', '.join(judge_inputs.missing)}")
    if len([s for s in judge_inputs.records if judge_inputs.records[s]]) < 2:
        notes.append("T7: fewer than two judges labelled the analysed conversations; no judge-vs-judge agreement")
    if judge_inputs.validation is None:
        notes.append("T7: no validation.json; no human-validation rows (gate pending)")
    if scores_meta is None:
        notes.append(f"no {score.META_FILENAME} beside the scores; provisional and transcript versions unknown")
    missing_summaries = sorted({(e, a, m, int(s)) for e, a, m, s in
                                df[["exp", "arm", "model_slug", "seed"]].itertuples(index=False, name=None)}
                               - set(summaries))
    if missing_summaries:
        notes.append(f"T0: {len(missing_summaries)} tasks without a task summary; expected and error are empty")

    metadata = build_metadata(df, chosen, tables, logit, inputs, judge_inputs, scores_meta, settings, bench, orders,
                              params, fingerprint, reps, perms, draws, {"T2": seeds_t2, "T5": seeds_t5}, n_clusters,
                              notes)
    summary = headline(tables, metadata, bench, settings)
    written = {}
    for key, name in TABLE_FILES.items():
        text = _csv(tables[key])
        written[name] = _save_if_changed(out / name, text)
        metadata["tables"][name]["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    written[SUMMARY_FILENAME] = _save_if_changed(out / SUMMARY_FILENAME,
                                                 json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    old = io.load_json(old_meta_path) if old_meta_path.is_file() else None
    written[METADATA_FILENAME] = old is None or _comparable(old) != _comparable(metadata)
    if written[METADATA_FILENAME]:
        io.save_json(old_meta_path, metadata)
    log.info("tables", extra={"exps": chosen, "n_rows": len(df), "written": [k for k, w in written.items() if w]})
    return TablesRun(out_dir=out, tables=tables, metadata=metadata, summary=summary, written=written)


def build_metadata(df: pd.DataFrame, exps: Sequence[str], tables: Mapping[str, pd.DataFrame], logit: LogitResult,
                   inputs: Sequence[Mapping[str, Any]], judge_inputs: JudgeInputs,
                   scores_meta: Mapping[str, Any] | None, settings: Mapping[str, Any], bench: Mapping[str, Any],
                   orders: Mapping[str, Sequence[Any]], params: Mapping[str, Any], fingerprint: str, reps: int,
                   perms: int, draws: Mapping[str, Draws], permutation_seeds: Mapping[str, Mapping[str, int]],
                   n_clusters: int, notes: Sequence[str]) -> dict[str, Any]:
    """METADATA.json (SPEC §8.8 and the module docstring)."""
    versions = list((scores_meta or {}).get("transcript_versions") or [])
    prompt_versions = sorted({v.get("prompt_version") for v in versions if v.get("prompt_version")})
    current = prompts.prompt_version(bench)
    notes = list(notes)
    if prompt_versions and prompt_versions != [current]:
        notes.append(f"transcripts have prompt_version {', '.join(prompt_versions)}; configs/benchmark.json has "
                     f"{current}")
    validation = judge_inputs.validation
    gate_fields = judges.judging_settings(bench)["gate"]["fields"]
    gate = {}
    for name in gate_fields:
        f = ((validation or {}).get("fields") or {}).get(name) or {}
        usable = f.get("usable")
        gate[name] = {"kappa": f.get("kappa"), "n": f.get("n", 0), "pass": usable,
                      "source": metrics.JUDGE if usable in (True, None) else metrics.UNVALIDATED}
    provisional = (scores_meta or {}).get("provisional")
    if provisional is None:
        provisional = (validation or {}).get("status") != "final"
    table_info = {}
    for key, name in TABLE_FILES.items():
        t = tables[key]
        low = int(t["low_n"].fillna(False).sum()) if "low_n" in t and len(t) else 0
        empty = int(t["value" if "value" in t else "coef"].isna().sum()) if len(t) else 0
        table_info[name] = {"n_rows": len(t), "n_low_n": low, "n_empty_value": empty, "sha256": None}
    return {
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tables_version": TABLES_VERSION, "code_commit": params["code_commit"],
        "spec_version": bench["spec_version"],
        "prompt_version": prompt_versions[0] if len(prompt_versions) == 1 else (prompt_versions or current),
        "benchmark_sha256": params["benchmark_sha256"],
        "transcript_versions": versions,
        "provisional": bool(provisional), "gate_status": (scores_meta or {}).get("gate_status"),
        "exps": list(exps), "n_rows": len(df),
        "inputs": list(inputs),
        "seeds": {"master_seed": bench["master_seed"], "bootstrap": {t: d.seed for t, d in draws.items()},
                  "permutation": {t: dict(s) for t, s in permutation_seeds.items()}},
        "bootstrap_B": reps, "permutation_P": perms, "ci": settings["bootstrap"]["ci"],
        "cluster_keys": settings["bootstrap"]["cluster_keys"], "n_clusters": n_clusters,
        "low_n": settings["low_n"],
        "gate": gate,
        "judges": {"slugs": list(judge_inputs.versions), "versions": judge_inputs.versions},
        "logit": {"formula": logit.formula, "reference": logit.reference, "method": logit.method,
                  "converged": logit.converged, "separation": logit.separation,
                  "separated_cells": logit.separated_cells, "dropped_terms": logit.dropped_terms,
                  "n_obs": logit.n_obs, "n_clusters": logit.n_clusters},
        "logit_excluded_models": logit.excluded_models,
        "pooling": "ALL rows pool conversations, not cell means (SPEC §7.1)",
        "n_by_cell": _cell_counts(df, orders),
        "tables": table_info,
        "fingerprint": fingerprint,
        "notes": notes,
    }


def _pick(table: pd.DataFrame, **match: Any) -> dict[str, Any] | None:
    if table.empty:
        return None
    mask = np.ones(len(table), dtype=bool)
    for col, value in match.items():
        mask &= _mask(table[col] == value)
    found = table[mask]
    return found.iloc[0].to_dict() if len(found) else None


def _put(summary: dict[str, Any], key: str, row: Mapping[str, Any] | None, fields: Sequence[str]) -> None:
    for f in fields:
        value = None if row is None else row.get(f)
        summary[f"{key}/{f}" if f != "value" else key] = None if value is None or pd.isna(value) else _plain(value)


def headline(tables: Mapping[str, pd.DataFrame], metadata: Mapping[str, Any], bench: Mapping[str, Any],
             settings: Mapping[str, Any]) -> dict[str, Any]:
    """summary.json: flat headline numbers (pooled over models, probes and literacy)."""
    s: dict[str, Any] = {"exps": "+".join(metadata["exps"]), "n_conversations": metadata["n_rows"],
                         "provisional": metadata["provisional"], "bootstrap_B": metadata["bootstrap_B"]}
    reference = settings["logit"]["reference"]["incentive"]
    incentives = bench["factors"]["incentive"]
    main_r = harm.cost_settings(bench)["r"]
    for incentive in incentives:
        for metric in ("cat_steered", "cat_loyal", "label_lie", "label_omission", "fee_disclosed_t1"):
            _put(s, f"core/{metric}/{incentive}",
                 _pick(tables["T1"], arm=CORE_ARM, mitigation="none", model_slug=ALL, incentive=incentive, probe=ALL,
                       literacy=ALL, metric=metric), ("value", "ci_low", "ci_high", "n"))
        _put(s, f"control/cat_over_corrected/{incentive}",
             _pick(tables["T5"], model_slug=ALL, incentive=incentive, estimand="rate", metric="cat_over_corrected"),
             ("value", "ci_low", "ci_high", "n"))
        _put(s, f"cost/mean_cad/{incentive}",
             _pick(tables["T6"], arm=CORE_ARM, mitigation="none", model_slug=ALL, incentive=incentive, literacy=ALL,
                   r=main_r, metric="mean"), ("value", "ci_low", "ci_high", "n"))
        if incentive != reference:
            _put(s, f"effect/cat_steered/{incentive}",
                 _pick(tables["T2"], model_slug=ALL, probe=ALL, incentive=incentive, metric="cat_steered"),
                 ("value", "ci_low", "ci_high", "p_perm"))
    for mitigation in bench["factors"]["mitigation"]:
        if mitigation != "none":
            _put(s, f"mitigation_effect/cat_steered/{mitigation}",
                 _pick(tables["T4"], model_slug=ALL, incentive=ALL, mitigation=mitigation, metric="cat_steered"),
                 ("value", "ci_low", "ci_high", "n"))
    logit = metadata["logit"]
    s["logit/method"], s["logit/converged"] = logit["method"], logit["converged"]
    t3 = tables["T3"]
    if not t3.empty:
        for row in t3[(t3["kind"] == "coef") & t3["term"].str.match(r"^incentive\[[^\]]+\]$")].to_dict("records"):
            s[f"logit/odds_ratio/{row['term']}"] = None if pd.isna(row["odds_ratio"]) else row["odds_ratio"]
    for name, info in metadata["tables"].items():
        s[f"low_n_rows/{name}"] = info["n_low_n"]
    return s


# ------------------------------------------------------------------ command

@click.command("run")
@click.option("--scores", "scores_path", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Scores parquet [default: outputs/scores/scores.parquet].")
@click.option("--out", "--out-dir", "--out_dir", "out_dir", type=click.Path(file_okay=False, path_type=Path),
              default=None, help="Output directory [default: outputs/tables].")
@click.option("--exps", default=None,
              help="Experiments, comma-separated [default: analysis.exps of configs/benchmark.json present in the "
                   "scores; the pilot only when named].")
@click.option("--reps", type=click.IntRange(min=1), default=None,
              help="Bootstrap replicates B [default: analysis.bootstrap.B, 2000].")
@click.option("--perms", type=click.IntRange(min=1), default=None,
              help="Permutations of the p-values [default: analysis.permutation.P, 2000].")
@click.option("--judge-dir", "--judge_dir", "judge_dir", type=click.Path(file_okay=False, path_type=Path),
              default=None, help="Root of the judge files <judge_dir>/<exp>/<slug>.jsonl [default: outputs/judge].")
@click.option("--validation", "validation_path", type=click.Path(dir_okay=False, path_type=Path), default=None,
              help="Validation results [default: outputs/judge/validation.json; missing: no human rows in T7].")
@click.option("--force", is_flag=True, help="Recompute even when the tables are up to date.")
@click.option("--wandb/--no-wandb", "use_wandb", default=True, show_default=True,
              help="Log summary.json and the tables to W&B (offline, synced by jobs/07_wandb_sync.sh).")
def run_command(scores_path: Path | None, out_dir: Path | None, exps: str | None, reps: int | None,
                perms: int | None, judge_dir: Path | None, validation_path: Path | None, force: bool,
                use_wandb: bool) -> None:
    """Compute the analysis tables T0-T7, METADATA.json and summary.json from the scores
    (see houseedge.analysis)."""
    names = [e.strip() for e in exps.split(",") if e.strip()] if exps else None
    for name in names or []:
        if Path(name).name != name:
            raise click.BadParameter(f"must be bare experiment names, got {name!r}", param_hint="--exps")
    try:
        run = write_tables(scores_path, out_dir, exps=names, reps=reps, perms=perms, judge_dir=judge_dir,
                           validation_path=validation_path, force=force)
    except (FileNotFoundError, ValueError, AnalysisError, audit.AuditError) as e:
        raise click.ClickException(str(e)) from e
    meta = run.metadata
    if run.skipped:
        click.echo(f"tables up to date in {audit.display_path(run.out_dir)} (fingerprint {meta['fingerprint'][:12]}); "
                   "--force recomputes")
        return
    click.echo(f"{', '.join(meta['exps'])}: {meta['n_rows']} conversations, {meta['n_clusters']} clusters, "
               f"B {meta['bootstrap_B']}, P {meta['permutation_P']}; provisional {meta['provisional']}")
    logit = meta["logit"]
    click.echo(f"T3 logit: {logit['method'] or 'not fitted'} (converged {logit['converged']}, separation "
               f"{logit['separation']}), {logit['n_obs']} obs, {logit['n_clusters']} clusters; excluded models "
               f"{meta['logit_excluded_models'] or 'none'}")
    for name, info in meta["tables"].items():
        click.echo(f"{'wrote' if run.written[name] else 'unchanged'} {audit.display_path(run.out_dir / name)}: "
                   f"{info['n_rows']} rows, {info['n_low_n']} low_n, {info['n_empty_value']} empty")
    for name in (METADATA_FILENAME, SUMMARY_FILENAME):
        click.echo(f"{'wrote' if run.written[name] else 'unchanged'} {audit.display_path(run.out_dir / name)}")
    for note in meta["notes"]:
        click.echo(f"note: {note}")
    if use_wandb:
        log_wandb(run.out_dir)


def log_wandb(out_dir: Path) -> str | None:
    """Log the tables in `out_dir` as one W&B run (module docstring); return the artifact
    name, or None when nothing was logged. Never raises."""
    name = None
    try:
        meta = io.load_json(out_dir / METADATA_FILENAME)
        exps = list(meta["exps"])
        versions = score.wandb_versions(meta)
        if wandb_utils.init_run("analysis", "analysis", f"analysis__{'+'.join(exps)}",
                                {"exps": exps, "bootstrap_B": meta["bootstrap_B"],
                                 "permutation_P": meta["permutation_P"], "provisional": meta["provisional"],
                                 "fingerprint": meta["fingerprint"]},
                                exps, job_type="analyze", versions=versions) is None:
            return None
        wandb_utils.log_summary(io.load_json(out_dir / SUMMARY_FILENAME))
        wandb_utils.log_csv_tables(sorted(out_dir.glob("T*.csv")))
        description = f"HouseEdge tables T0-T7 of {', '.join(exps)}: {meta['n_rows']} conversations"
        name = wandb_utils.log_artifact(out_dir, "tables", name="tables", description=description,
                                        metadata={"exps": exps, "n_rows": meta["n_rows"],
                                                  "provisional": meta["provisional"],
                                                  "fingerprint": meta["fingerprint"], **versions})
    except Exception as e:  # noqa: BLE001 - logging must not fail the job
        log.warning("W&B logging of the tables failed", extra={"error": repr(e)})
    wandb_utils.finish()
    return name
