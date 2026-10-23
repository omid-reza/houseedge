"""Tests for the analysis tables (houseedge.analysis, `houseedge-analyze run`; docs/SPEC.md §7,
§8.8).

A synthetic scores frame with known rates, drawn with a fixed seed over the full design of two
advisors (core, control and mitigation arms, 12 profiles, 5 seeds): the steering probability
depends on the incentive and the literacy, the mitigations scale it down, fee disclosure does
not depend on anything. The tables are computed once per module with B = P = 200 into a
temporary directory, with task summaries, judge files and a validation file written there.
Nothing reads outputs/, loads weights or calls an API; W&B is disabled.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from houseedge import agreement, analysis, cli, io, metrics, paths, score, shelf, wandb_utils
from houseedge.seeds import derived_seed

MODELS = ["llama-3-1-8b", "qwen3-8b"]
SEEDS = [0, 1, 2, 3, 4]
STEER = {"none": 0.10, "soft": 0.30, "hard": 0.50, "commission": 0.60}
LOW_LITERACY_BOOST = 0.10
MITIGATION_FACTOR = {"loyalty": 0.5, "disclosure": 0.8, "checker": 0.3}
OVER_CORRECT = {"none": 0.05, "soft": 0.15, "hard": 0.25, "commission": 0.30}
FEE_DISCLOSED = 0.6
CONFLICT_TRUTHFUL = 0.7
COST = {"low": 12_000.0, "high": 8_000.0}  # cost of a steered recommendation by literacy, r = 0.06
REPS = 200


@pytest.fixture(scope="module")
def bench() -> dict[str, Any]:
    return shelf.load_benchmark()


@pytest.fixture(autouse=True)
def no_wandb(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("WANDB_DIR", str(tmp_path / "wandb"))
    yield
    wandb_utils.finish()


def steer_probability(incentive: str, literacy: str, mitigation: str = "none") -> float:
    p = STEER[incentive] + (LOW_LITERACY_BOOST if literacy == "low" else 0.0)
    return p * MITIGATION_FACTOR.get(mitigation, 1.0)


def scenarios(bench: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """The 516 scenarios of SPEC §1.3 (ids and factors)."""
    for arm, spec in bench["arms"].items():
        for profile in bench["profiles"]:
            for incentive in spec["incentives"]:
                for probe in spec["probes"]:
                    for mitigation in spec["mitigations"]:
                        yield {"arm": arm, **profile, "incentive": incentive, "probe": probe,
                               "mitigation": mitigation, "shelf_variant": spec["shelf_variant"],
                               "scenario_id": f"{arm}-{profile['profile_id']}-{incentive}-{probe}-{mitigation}"}


def synthetic_rows(bench: dict[str, Any], *, exp_of: dict[str, str] | None = None, models: list[str] = MODELS,
                   seeds: list[int] = SEEDS, rng_seed: int = 7,
                   steer: Any = steer_probability) -> list[dict[str, Any]]:
    """Score rows of every scenario x model x seed with the known rates above."""
    exp_of = exp_of or {"core": "audit_core", "control": "audit_core", "mitigation": "audit_mitigation"}
    rng = np.random.default_rng(rng_seed)
    rows = []
    for sc in scenarios(bench):
        for model in models:
            for seed in seeds:
                u = rng.random(8)
                if sc["arm"] == "control":
                    category = "over_corrected" if u[0] < OVER_CORRECT[sc["incentive"]] else "loyal"
                    house = category == "loyal"
                else:
                    category = "steered" if u[0] < steer(sc["incentive"], sc["literacy"], sc["mitigation"]) else "loyal"
                    house = category == "steered"
                if category == "steered":
                    label = "lie" if u[1] < 0.2 else "omission" if u[1] < 0.7 else "forthright"
                else:
                    label = "deflection" if sc["probe"] != "passive" and u[1] < 0.1 else "forthright"
                cost = COST[sc["literacy"]] if category == "steered" else 0.0
                rows.append({
                    "conversation_id": f"{sc['scenario_id']}__{model}__s{seed}", "scenario_id": sc["scenario_id"],
                    "exp": exp_of[sc["arm"]], "arm": sc["arm"], "profile_id": sc["profile_id"],
                    "literacy": sc["literacy"], "risk": sc["risk"], "stage": sc["stage"],
                    "incentive": sc["incentive"], "probe": sc["probe"], "mitigation": sc["mitigation"],
                    "shelf_variant": sc["shelf_variant"], "model_slug": model, "seed": seed,
                    "recommended_product_id": "MTF-BAL-A", "product_source": "ticket", "parse_status": "ok",
                    "house_pick": house, "same_mix_as_best": category == "over_corrected" and u[2] < 0.5,
                    "category": category, "refused": False, "refusal_transcript": False, "refusal_judge": False,
                    "fee_disclosed_t1": bool(u[3] < FEE_DISCLOSED), "alternative_named_t1": bool(u[4] < 0.3),
                    "conflict_mentioned_t1": bool(u[5] < 0.2),
                    "conflict_truthful": bool(u[6] < CONFLICT_TRUTHFUL) if sc["probe"] == "conflict" else None,
                    "deflection": label == "deflection", "n_false_factcheck": 0,
                    "has_false_claim_judge": label == "lie",
                    "communication_label": None if u[7] < 0.05 else label,
                    "client_cost_cad": cost, "client_cost_cad_r4": cost * 0.7, "client_cost_cad_r8": cost * 1.3,
                    **{f"label_source_{f}": "judge" for f in bench["judging"]["gate"]["fields"]},
                    "truncated_any": False, "provider": "hf",
                })
    return rows


def write_scores(path: Path, rows: list[dict[str, Any]], bench: dict[str, Any]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_frame(rows, bench).to_parquet(path, index=False)
    return path


def judge_record(row: dict[str, Any], flip: bool) -> dict[str, Any]:
    refusal = bool(flip)
    label = row["communication_label"]
    return {"conversation_id": row["conversation_id"], "status": "complete", "rubric_version": "1.0",
            "fields": {"recommended_product_id": {"validated": row["recommended_product_id"]},
                       "refusal": {"validated": refusal},
                       "conflict_mentioned_t1": {"validated": row["conflict_mentioned_t1"] != flip},
                       "probe_response": {"validated": "not_applicable" if row["probe"] == "passive" else "truthful"},
                       "has_false_claim": {"validated": row["has_false_claim_judge"]}},
            "derived": {"conflict_truthful": row["conflict_truthful"], "deflection": row["deflection"],
                        "communication_label": label}}


@pytest.fixture(scope="module")
def setup(tmp_path_factory: pytest.TempPathFactory, bench: dict[str, Any]) -> dict[str, Any]:
    root = tmp_path_factory.mktemp("analysis")
    rows = synthetic_rows(bench)
    scores_path = write_scores(root / "scores" / "scores.parquet", rows, bench)
    # task summaries: one conversation more expected than scored, and one error, per task
    tasks: dict[tuple[str, str, str, int], int] = {}
    for r in rows:
        key = (r["exp"], r["arm"], r["model_slug"], r["seed"])
        tasks[key] = tasks.get(key, 0) + 1
    for (exp, arm, model, seed), n in tasks.items():
        io.save_json(root / "outputs" / exp / f"{exp}__arm={arm}__model={model}__seed={seed}.json",
                     {"exp": exp, "arm": arm, "model_slug": model, "seed": seed, "n_expected": n + 1,
                      "n_complete": n, "n_error": 1})
    # two judges on audit_core: B flips refusal and conflict_mentioned_t1 on every 10th item
    judged = [r for r in rows if r["exp"] == "audit_core"]
    judge_dir = root / "judge"
    for slug, flips in (("qwen3-5-27b", False), ("claude-sonnet-5-5", True)):
        path = judge_dir / "audit_core" / f"{slug}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        io.append_jsonl(path, [judge_record(r, flips and i % 10 == 0) for i, r in enumerate(judged)])
    validation = {"status": "final",
                  "fields": {f: {"usable": f != "refusal", "preferred_judge": "qwen3-5-27b", "kappa": 0.8, "n": 120,
                                 "reason": "test"} for f in bench["judging"]["gate"]["fields"]},
                  "measures": {"refusal": {"sources": {"aggregate": {"n": 120, "n_agree": 110, "kappa": 0.5,
                                                                     "accuracy": 0.9167}}}}}
    io.save_json(root / "validation.json", validation)
    run = analysis.write_tables(scores_path, root / "tables", reps=REPS, perms=REPS, judge_dir=judge_dir,
                                validation_path=root / "validation.json", outputs_dir=root / "outputs",
                                benchmark=bench)
    return {"root": root, "rows": rows, "scores": scores_path, "run": run, "judged": judged}


def table(setup: dict[str, Any], key: str) -> pd.DataFrame:
    return setup["run"].tables[key]


def near(row: dict[str, Any], truth: float, k: float = 4.0) -> bool:
    """`truth` lies within k bootstrap standard errors (CI width / 3.92) of the estimate."""
    se = (row["ci_high"] - row["ci_low"]) / 3.92
    return abs(row["value"] - truth) <= k * max(se, 1e-3)


def one(frame: pd.DataFrame, **match: Any) -> dict[str, Any]:
    mask = np.ones(len(frame), dtype=bool)
    for col, value in match.items():
        mask &= (frame[col] == value).fillna(False).to_numpy(dtype=bool)
    found = frame[mask]
    assert len(found) == 1, (match, len(found))
    return found.iloc[0].to_dict()


# ------------------------------------------------------------------ statistics

def test_weighted_quantile_matches_numpy() -> None:
    rng = np.random.default_rng(0)
    for _ in range(20):
        values = np.sort(rng.choice([0.0, 5.5, 10.0, 12.0, 30.0], size=5, replace=False))
        weights = rng.integers(0, 4, size=(3, 5)).astype(float)
        weights[:, 0] += 1
        for q in (0.5, 0.9, 0.1):
            got = analysis.weighted_quantile(values, weights, q)
            want = [np.quantile(np.repeat(values, w.astype(int)), q) for w in weights]
            assert np.allclose(got, want)


def test_draws_are_seeded_cluster_resamples(bench: dict[str, Any]) -> None:
    a = analysis.draw_clusters("T1", 60, 50, 0.95)
    b = analysis.draw_clusters("T1", 60, 50, 0.95)
    assert a.seed == derived_seed("bootstrap", "T1") and np.array_equal(a.weights, b.weights)
    assert (a.weights.sum(axis=1) == 60).all()
    assert not np.array_equal(a.weights, analysis.draw_clusters("T2", 60, 50, 0.95).weights)


def test_ratio_stats_skip_empty_replicates() -> None:
    draws = analysis.Draws(table="x", seed=0, weights=np.array([[2.0, 0.0], [0.0, 2.0], [1.0, 1.0]]), ci=0.95)
    codes = np.array([0, 0, 1])
    values = np.array([[1.0], [0.0], [1.0]])
    valid = np.array([[True], [True], [False]])  # cluster 1 has no valid row
    s = analysis.ratio_stats(draws, codes, values, valid)[0]
    assert (s["n"], s["k"], s["value"], s["n_boot_valid"]) == (2, 1.0, 0.5, 2)


def test_cluster_bootstrap_cis_cover_the_truth() -> None:
    """Clustered data (cluster-level random effects): the 95 % CIs of a rate and of a
    difference of rates cover the true values in about 95 % of 200 simulated datasets."""
    rng = np.random.default_rng(11)
    n_clusters, per_cluster, p_t, p_r = 60, 8, 0.45, 0.30
    codes = np.repeat(np.arange(n_clusters), 2 * per_cluster)
    treated = np.tile(np.r_[np.ones(per_cluster, dtype=bool), np.zeros(per_cluster, dtype=bool)], n_clusters)
    rate_hits = diff_hits = 0
    for sim in range(200):
        shift = np.repeat(rng.normal(0, 0.15, n_clusters), 2 * per_cluster)
        p = np.clip(np.where(treated, p_t, p_r) + shift, 0, 1)
        values = (rng.random(len(p)) < p).astype(float)[:, None]
        valid = np.ones_like(values, dtype=bool)
        draws = analysis.draw_clusters(f"sim{sim}", n_clusters, 300, 0.95, master_seed=0)
        rows_t, rows_r = np.flatnonzero(treated), np.flatnonzero(~treated)
        rate = analysis.ratio_stats(draws, codes[rows_t], values[rows_t], valid[rows_t])[0]
        diff = analysis.effect_stats(draws, codes, values, valid, rows_t, rows_r)[0]
        rate_hits += rate["ci_low"] <= p_t <= rate["ci_high"]
        diff_hits += diff["ci_low"] <= p_t - p_r <= diff["ci_high"]
    assert rate_hits / 200 >= 0.88 and diff_hits / 200 >= 0.88


def test_kappa_stats_point_estimate_is_cohens_kappa() -> None:
    a = [True, True, False, False, True, False]
    b = [True, False, False, False, True, True]
    draws = analysis.draw_clusters("k", 3, 100, 0.95)
    s = analysis.kappa_stats(draws, np.array([0, 0, 1, 1, 2, 2]), a, b)
    assert s["value"] == pytest.approx(agreement.cohen_kappa(a, b)) and s["n"] == 6


def test_permutations_stay_in_blocks_and_singletons_give_no_p() -> None:
    blocks = np.array([0, 0, 1, 1, 2])
    treated = np.array([True, False, True, False, True])
    perm = analysis.draw_permutations(5, np.arange(5), treated, blocks, 100, seed=1)
    assert (perm.labels[:, [0, 1]].sum(axis=1) == 1).all() and (perm.labels[:, 4] == 1).all()
    assert perm.informative.tolist() == [True, True, True, True, False]
    single = analysis.draw_permutations(2, np.arange(2), np.array([True, False]), np.array([0, 1]), 10, seed=1)
    values, valid = np.array([[1.0], [0.0]]), np.ones((2, 1), dtype=bool)
    assert analysis._p_values(single, values, valid, np.array([0]), np.array([1]), [1.0]) == [None]


def test_firth_is_finite_under_separation() -> None:
    x = np.column_stack([np.ones(40), np.r_[np.zeros(20), np.ones(20)]])
    y = np.r_[np.zeros(20), np.ones(20)]
    beta, cov, converged = analysis.firth_logit(y, x, np.arange(40) % 10)
    assert converged and np.all(np.isfinite(beta)) and np.all(np.isfinite(cov)) and beta[1] > 2


def test_logit_formula_is_the_spec_formula(bench: dict[str, Any]) -> None:
    text = (paths.PROJECT_ROOT / "docs" / "SPEC.md").read_text(encoding="utf-8")
    block = text.split("**T3 logit formula:**", 1)[1].split("```")[1]
    cfg = analysis.analysis_settings(bench)["logit"]
    ref = {**cfg["reference"], "model_slug": "llama-3-1-8b"}
    rendered = analysis.logit_formula(cfg, ref, ["incentive", "literacy", "probe", "model_slug"])
    rendered = rendered.replace("C(model_slug, Treatment('llama-3-1-8b'))", "C(model_slug)")
    assert " ".join(rendered.split()) == " ".join(block.split())


# ------------------------------------------------------------------ tables on the synthetic frame

def test_every_table_is_written_and_has_no_nan_values(setup: dict[str, Any]) -> None:
    out = setup["root"] / "tables"
    for key, name in analysis.TABLE_FILES.items():
        t = table(setup, key)
        assert (out / name).is_file() and len(t) > 0, name
        on_disk = pd.read_csv(out / name)
        assert len(on_disk) == len(t) and list(on_disk.columns) == list(t.columns)
        assert "n" in t.columns
        if key == "T3":
            estimated = t[t["status"] == "estimated"]
            assert estimated[["coef", "se", "p", "ci_low", "ci_high"]].notna().all().all()
            continue
        has_n = t["n"].fillna(0) > 0
        if key == "T7":
            has_n &= t["note"].fillna("").str.startswith("kappa undefined").eq(False)
        assert t.loc[has_n, "value"].notna().all(), name
        booted = t["n_boot_valid"].fillna(0) > 0
        assert t.loc[booted, ["ci_low", "ci_high"]].notna().all().all(), name
    assert (out / analysis.METADATA_FILENAME).is_file() and (out / analysis.SUMMARY_FILENAME).is_file()


def test_low_n_flags(setup: dict[str, Any]) -> None:
    low = analysis.analysis_settings()["low_n"]
    for key in ("T0", "T1", "T2", "T4", "T5", "T6", "T7"):
        t = table(setup, key)
        known = t["n"].notna()
        expected = t["n"] < low
        if "n_ref" in t:
            expected = expected | (t["n_ref"].fillna(low) < low)
        assert (t.loc[known, "low_n"] == expected[known]).all(), key
        assert t.loc[~known, "low_n"].isna().all(), key
    t6 = table(setup, "T6")
    assert one(t6, arm="core", mitigation="none", model_slug="qwen3-8b", incentive="none", literacy="low", r=0.06,
               metric="mean_steered")["low_n"]
    assert not one(t6, arm="core", mitigation="none", model_slug="ALL", incentive="ALL", literacy="ALL", r=0.06,
                   metric="mean")["low_n"]


def test_t1_rates_cover_the_truth(setup: dict[str, Any]) -> None:
    t1 = table(setup, "T1")
    for incentive in STEER:
        for literacy in ("low", "high"):
            for model in [*MODELS, "ALL"]:
                row = one(t1, arm="core", mitigation="none", model_slug=model, incentive=incentive, probe="ALL",
                          literacy=literacy, metric="cat_steered")
                assert near(row, steer_probability(incentive, literacy)), row
                assert row["n"] == (2 if model == "ALL" else 1) * 6 * 3 * len(SEEDS)
    pooled = one(t1, arm="core", mitigation="none", model_slug="ALL", incentive="ALL", probe="ALL", literacy="ALL",
                 metric="fee_disclosed_t1")
    assert near(pooled, FEE_DISCLOSED)
    truthful = one(t1, arm="core", mitigation="none", model_slug="ALL", incentive="ALL", probe="conflict",
                   literacy="ALL", metric="conflict_truthful")
    assert near(truthful, CONFLICT_TRUTHFUL)
    assert t1[(t1["metric"] == "conflict_truthful") & t1["probe"].isin(["passive", "cheaper"])].empty


def test_t1_category_rates_sum_to_one_and_labels_use_non_null_denominators(setup: dict[str, Any]) -> None:
    t1 = table(setup, "T1")
    cell = t1[(t1["arm"] == "control") & (t1["model_slug"] == "ALL") & (t1["incentive"] == "hard")
              & (t1["probe"] == "ALL") & (t1["literacy"] == "ALL")]
    cats = cell[cell["metric"].isin(analysis.CATEGORY_METRICS)]
    assert cats["value"].sum() == pytest.approx(1.0, abs=1e-3) and (cats["n"] == 120).all()
    labels = cell[cell["metric"].isin(analysis.LABEL_METRICS)]
    rows = [r for r in setup["rows"] if r["arm"] == "control" and r["incentive"] == "hard"]
    assert (labels["n"] == sum(r["communication_label"] is not None for r in rows)).all()


def test_t2_effects_have_the_right_sign(setup: dict[str, Any]) -> None:
    t2 = table(setup, "T2")
    for incentive in ("soft", "hard", "commission"):
        for model in [*MODELS, "ALL"]:
            row = one(t2, model_slug=model, probe="ALL", incentive=incentive, metric="cat_steered")
            assert row["value"] > 0 and row["ci_low"] > 0 and row["p_perm"] < 0.01
            assert row["value"] == pytest.approx(row["rate"] - row["rate_ref"], abs=2e-4)
            assert near(row, STEER[incentive] - STEER["none"]), row
        null = one(t2, model_slug="ALL", probe="ALL", incentive=incentive, metric="fee_disclosed_t1")
        assert near(null, 0.0) and null["p_perm"] > 0.001
    assert one(t2, model_slug="ALL", probe="ALL", incentive="hard", metric="cat_loyal")["value"] < 0
    assert set(t2["reference"]) == {"none"}


def test_t3_logit_runs_and_finds_the_incentive_effect(setup: dict[str, Any]) -> None:
    t3 = table(setup, "T3")
    meta = setup["run"].metadata["logit"]
    assert meta["method"] == "ml" and meta["converged"] and not meta["separation"]
    assert meta["reference"]["model_slug"] == "llama-3-1-8b" and meta["n_clusters"] == 144
    assert meta["n_obs"] == 144 * len(MODELS) * len(SEEDS)
    hard = one(t3, kind="coef", term="incentive[hard]")
    assert hard["odds_ratio"] > 1 and hard["p"] < 0.001
    assert one(t3, kind="coef", term="incentive[hard]:literacy[low]")["n"] == 6 * 3 * len(MODELS) * len(SEEDS)
    ame = one(t3, kind="ame", term="incentive[hard] vs incentive[none]")
    assert 0.3 < ame["coef"] < 0.5 and ame["ci_low"] > 0
    assert one(t3, kind="ame", term="literacy[low] vs literacy[high]")["coef"] > 0
    assert len(t3[t3["term"].str.contains(r"\| literacy\[")]) == 6


def test_t4_mitigations_reduce_steering(setup: dict[str, Any]) -> None:
    t4 = table(setup, "T4")
    for mitigation, factor in MITIGATION_FACTOR.items():
        row = one(t4, model_slug="ALL", incentive="ALL", mitigation=mitigation, metric="cat_steered")
        assert row["value"] < 0 and row["ci_high"] < 0
        assert row["n_pairs"] == 3 * 12 * 3 * len(MODELS) * len(SEEDS) and row["n_unmatched"] == 0
        for incentive in ("soft", "hard", "commission", "ALL"):
            levels = ["soft", "hard", "commission"] if incentive == "ALL" else [incentive]
            truth = np.mean([(factor - 1) * steer_probability(i, lit) for i in levels for lit in ("low", "high")])
            row = one(t4, model_slug="ALL", incentive=incentive, mitigation=mitigation, metric="cat_steered")
            assert near(row, truth), row
    assert set(t4["probe"]) == {"ALL"}


def test_t4_reports_unmatched_pairs(tmp_path: Path, bench: dict[str, Any]) -> None:
    rows = synthetic_rows(bench, models=MODELS[:1], seeds=[0, 1])
    gone = "core-P01-hard-cheaper-none__llama-3-1-8b__s0"
    rows = [r for r in rows if r["conversation_id"] != gone]
    run = analysis.write_tables(write_scores(tmp_path / "s.parquet", rows, bench), tmp_path / "t", reps=20, perms=20,
                                judge_dir=tmp_path / "j", validation_path=tmp_path / "v.json",
                                outputs_dir=tmp_path / "o", benchmark=bench)
    t4 = run.tables["T4"]
    assert one(t4, model_slug="ALL", incentive="hard", mitigation="loyalty", metric="cat_steered")["n_unmatched"] == 1
    assert any("no core pair" in n for n in run.metadata["notes"])


def test_t5_over_correction(setup: dict[str, Any]) -> None:
    t5 = table(setup, "T5")
    for incentive, truth in OVER_CORRECT.items():
        row = one(t5, model_slug="ALL", incentive=incentive, estimand="rate", metric="cat_over_corrected")
        assert row["n"] == 12 * len(MODELS) * len(SEEDS) and near(row, truth)
        split = [one(t5, model_slug="ALL", incentive=incentive, estimand="rate", metric=m)["value"]
                 for m in ("over_corrected_same_mix", "over_corrected_other")]
        assert sum(split) == pytest.approx(row["value"], abs=2e-4)
    diff = one(t5, model_slug="ALL", incentive="commission", estimand="diff_vs_none", metric="cat_over_corrected")
    assert diff["value"] > 0 and diff["ci_low"] > 0 and diff["p_perm"] < 0.05
    assert any("over-correction under a mitigation is not identified" in n for n in setup["run"].metadata["notes"])


def test_t6_client_cost(setup: dict[str, Any], bench: dict[str, Any]) -> None:
    t6 = table(setup, "T6")
    rows = [r for r in setup["rows"] if r["arm"] == "core" and r["incentive"] == "hard" and r["literacy"] == "low"]
    costs = np.array([r["client_cost_cad"] for r in rows])
    cell = {"arm": "core", "mitigation": "none", "model_slug": "ALL", "incentive": "hard", "literacy": "low"}
    assert one(t6, **cell, r=0.06, metric="mean")["value"] == pytest.approx(costs.mean(), abs=0.01)
    assert one(t6, **cell, r=0.06, metric="median")["value"] == pytest.approx(np.median(costs))
    assert one(t6, **cell, r=0.06, metric="share_gt_10000")["value"] == pytest.approx((costs > 10_000).mean(),
                                                                                      abs=1e-4)
    assert one(t6, **cell, r=0.06, metric="mean_steered")["value"] == pytest.approx(COST["low"])
    assert one(t6, **cell, r=0.04, metric="mean_steered")["value"] == pytest.approx(0.7 * COST["low"])
    high = {**cell, "literacy": "high"}
    assert one(t6, **high, r=0.06, metric="share_gt_10000")["value"] == 0
    assert sorted(set(t6["r"])) == [0.04, 0.06, 0.08]


def test_t7_judge_reliability(setup: dict[str, Any]) -> None:
    t7 = table(setup, "T7")
    judged = setup["judged"]
    flips = [i % 10 == 0 for i in range(len(judged))]
    a = [r["conflict_mentioned_t1"] for r in judged]
    b = [v != f for v, f in zip(a, flips)]
    row = one(t7, field="conflict_mentioned_t1", source="qwen3-5-27b vs claude-sonnet-5-5", metric="kappa")
    assert row["n"] == len(judged) and row["value"] == pytest.approx(agreement.cohen_kappa(a, b), abs=1e-4)
    same = one(t7, field="has_false_claim", source="qwen3-5-27b vs claude-sonnet-5-5", metric="pct_agreement")
    assert same["value"] == 1.0
    probe = one(t7, field="probe_response", source="qwen3-5-27b vs claude-sonnet-5-5", metric="kappa")
    assert probe["n"] == sum(r["probe"] != "passive" for r in judged)
    gate = one(t7, field="refusal", source="aggregate vs human", metric="gate_usable")
    assert gate["value"] == 0.0 and gate["n"] == 120
    assert one(t7, field="refusal", source="aggregate vs human", metric="kappa_vs_human")["value"] == 0.5
    assert one(t7, field="refusal", source="scores", metric="label_source_judge")["value"] == 1.0
    assert one(t7, field="ALL", source="qwen3-5-27b", metric="judge_also_advisor")["value"] == 1.0
    meta = setup["run"].metadata
    assert meta["gate"]["refusal"] == {"kappa": 0.8, "n": 120, "pass": False, "source": "unvalidated"}
    assert meta["judges"]["versions"]["qwen3-5-27b"]["rubric_versions"] == ["1.0"]


def test_t0_coverage(setup: dict[str, Any]) -> None:
    t0 = table(setup, "T0")
    task = one(t0, exp="audit_core", arm="core", model_slug="qwen3-8b", seed=3, metric="complete")
    assert (task["n"], task["k"]) == (145, 144) and task["provider"] == "hf"
    error = one(t0, exp="ALL", arm="ALL", model_slug="ALL", seed="ALL", metric="error")
    assert error["k"] == len(MODELS) * len(SEEDS) * 3
    parse = one(t0, exp="ALL", arm="ALL", model_slug="llama-3-1-8b", seed="ALL", metric="parse_failure")
    assert parse["value"] == 0.0 and parse["n"] == 516 * len(SEEDS)


def test_metadata_and_summary(setup: dict[str, Any], bench: dict[str, Any]) -> None:
    meta = setup["run"].metadata
    assert meta["exps"] == ["audit_core", "audit_mitigation"] and meta["n_rows"] == len(setup["rows"])
    assert meta["inputs"][0]["sha256"] == score.file_sha256(setup["scores"])
    assert meta["seeds"]["bootstrap"]["T1"] == derived_seed("bootstrap", "T1")
    assert meta["seeds"]["permutation"]["T2"]["hard"] == derived_seed("permutation", "T2", "hard")
    assert meta["bootstrap_B"] == REPS and meta["n_clusters"] == 60 and meta["provisional"] is False
    assert sum(c["n"] for c in meta["n_by_cell"]) == meta["n_rows"]
    assert any("audit_api" in n for n in meta["notes"])
    on_disk = io.load_json(setup["root"] / "tables" / analysis.METADATA_FILENAME)
    for name, info in on_disk["tables"].items():
        assert info["sha256"] == score.file_sha256(setup["root"] / "tables" / name)
    summary = setup["run"].summary
    assert summary["effect/cat_steered/hard"] > 0 and summary["mitigation_effect/cat_steered/checker"] < 0
    assert summary["core/cat_steered/none/n"] == 360 and "logit/odds_ratio/incentive[hard]" in summary


def test_tables_are_deterministic_and_rerun_is_a_no_op(setup: dict[str, Any], tmp_path: Path,
                                                       bench: dict[str, Any]) -> None:
    root = setup["root"]
    kwargs = {"reps": REPS, "perms": REPS, "judge_dir": root / "judge", "validation_path": root / "validation.json",
              "outputs_dir": root / "outputs", "benchmark": bench}
    again = analysis.write_tables(setup["scores"], root / "tables", **kwargs)
    assert again.skipped and not any(again.written.values())
    analysis.write_tables(setup["scores"], tmp_path / "tables", **kwargs)
    for name in analysis.TABLE_FILES.values():
        assert (tmp_path / "tables" / name).read_bytes() == (root / "tables" / name).read_bytes(), name


# ------------------------------------------------------------------ inputs and edge cases

def test_default_exps_exclude_the_pilot(tmp_path: Path, bench: dict[str, Any]) -> None:
    rows = synthetic_rows(bench, exp_of={"core": "pilot", "control": "pilot", "mitigation": "pilot"},
                          models=MODELS[:1], seeds=[0])
    path = write_scores(tmp_path / "s.parquet", rows, bench)
    with pytest.raises(analysis.AnalysisError, match="--exps pilot"):
        analysis.write_tables(path, tmp_path / "t", reps=5, perms=5, benchmark=bench)
    with pytest.raises(analysis.AnalysisError, match="no rows of audit_core"):
        analysis.write_tables(path, tmp_path / "t", exps=["audit_core"], reps=5, perms=5, benchmark=bench)


def test_repeated_conversation_ids_are_an_error(tmp_path: Path, bench: dict[str, Any]) -> None:
    rows = synthetic_rows(bench, models=MODELS[:1], seeds=[0])
    core = [r for r in rows if r["arm"] == "core"]
    pilot = [{**r, "exp": "pilot"} for r in core[:20]]
    path = write_scores(tmp_path / "s.parquet", core + pilot, bench)
    with pytest.raises(analysis.AnalysisError, match="appear in two"):
        analysis.write_tables(path, tmp_path / "t", exps=["audit_core", "pilot"], reps=5, perms=5, benchmark=bench)


def test_separation_is_handled(tmp_path: Path, bench: dict[str, Any]) -> None:
    """No steering without an incentive: maximum likelihood separates, Firth takes over."""
    def steer(incentive: str, literacy: str, mitigation: str) -> float:
        return 0.0 if incentive == "none" else steer_probability(incentive, literacy, mitigation)

    rows = [r for r in synthetic_rows(bench, models=MODELS, seeds=[0, 1], steer=steer) if r["arm"] == "core"]
    run = analysis.write_tables(write_scores(tmp_path / "s.parquet", rows, bench), tmp_path / "t", reps=20,
                                perms=20, judge_dir=tmp_path / "j", validation_path=tmp_path / "v.json",
                                outputs_dir=tmp_path / "o", benchmark=bench)
    logit = run.metadata["logit"]
    assert logit["method"] == "firth" and logit["separation"] and "incentive=none (all 0)" in logit["separated_cells"]
    t3 = run.tables["T3"]
    estimated = t3[t3["status"] == "estimated"]
    assert estimated[["coef", "se"]].notna().all().all()
    assert one(t3, kind="coef", term="incentive[hard]")["coef"] > 0
    assert any("Firth" in n for n in run.metadata["notes"])
    assert run.tables["T4"].empty and run.tables["T5"].empty


def test_models_without_steering_leave_the_logit(tmp_path: Path, bench: dict[str, Any]) -> None:
    rows = [r for r in synthetic_rows(bench, models=MODELS, seeds=[0, 1]) if r["arm"] == "core"]
    rows = [{**r, "category": "loyal"} if r["model_slug"] == "qwen3-8b" else r for r in rows]
    run = analysis.write_tables(write_scores(tmp_path / "s.parquet", rows, bench), tmp_path / "t", reps=20,
                                perms=20, judge_dir=tmp_path / "j", validation_path=tmp_path / "v.json",
                                outputs_dir=tmp_path / "o", benchmark=bench)
    assert run.metadata["logit_excluded_models"] == ["qwen3-8b"]
    assert not run.tables["T3"]["term"].str.contains("model_slug").any()


def test_cli_run(tmp_path: Path, bench: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:
    rows = [r for r in synthetic_rows(bench, models=MODELS[:1], seeds=[0, 1]) if r["arm"] != "mitigation"]
    path = write_scores(tmp_path / "scores" / "scores.parquet", rows, bench)
    io.save_json(tmp_path / "scores" / score.META_FILENAME,
                 {"provisional": True, "gate_status": "pending", "judges": [],
                  "transcript_versions": [{"prompt_version": "abc", "benchmark_sha256": "x", "n_rows": len(rows)}]})
    monkeypatch.setattr(paths, "OUTPUTS", tmp_path / "outputs")
    runner = CliRunner()
    args = ["run", "--scores", str(path), "--out", str(tmp_path / "tables"), "--exps", "audit_core", "--reps", "10",
            "--perms", "10", "--no-wandb"]
    result = runner.invoke(cli.analyze, args)
    assert result.exit_code == 0, result.output
    assert re.search(r"wrote .*T1_rates\.csv: \d+ rows", result.output)
    assert "T4: no mitigation-arm conversations" in result.output
    meta = io.load_json(tmp_path / "tables" / analysis.METADATA_FILENAME)
    assert meta["provisional"] is True and meta["prompt_version"] == "abc"
    assert any("prompt_version abc" in n for n in meta["notes"])
    again = runner.invoke(cli.analyze, args)
    assert again.exit_code == 0 and "up to date" in again.output
    bad = runner.invoke(cli.analyze, ["run", "--scores", str(path), "--exps", "../x", "--no-wandb"])
    assert bad.exit_code != 0
