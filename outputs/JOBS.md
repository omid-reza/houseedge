# Audit jobs

Submissions of the audit runs, newest last. Append one section per submission (job ids,
date, code commit). Status: `bash scripts/monitor.sh` (one report; at most once a minute).

## 2026-10-23 10:10 EDT: step 19

**Code:** commit `4dc5d95` ("step 19: full runs"), clean checkout. The jobs read the checkout
when they start, and transcripts record the HEAD at that moment as `code_commit`. That can
be the next commit ("step 19: job ids"), which adds only this file. Until the jobs finish,
leave `src/`, `configs/benchmark.json` and `data/processed/` unchanged: a rebuilt benchmark
makes the runner refuse the stale scenarios.

| Job id | Exp | Models | Array tasks | Resources per task | Time limit |
|---|---|---|---|---|---|
| 24861200 | `audit_core` | llama-3-1-8b, qwen3-8b | 20: indices 0-9, 30-39 (core and control × 5 seeds) | 6 cores, 64G, `gpu:h100_3g.40gb:1` | 0:30 |
| 24861201 | `audit_mitigation` | llama-3-1-8b, qwen3-8b | 10: indices 0-9 (mitigation × 5 seeds) | 6 cores, 64G, `gpu:h100_3g.40gb:1` | 1:00 |
| 24861202 | `pilot` | ministral-3-8b | 1: index 2 | 4 cores, 40G, `gpu:h100_3g.40gb:1` | 1:30 |
| 24861203 | `pilot` | gemma-3-12b, gpt-oss-20b, qwen3-5-27b | 3: indices 3-5 | 4 cores, 80G, `gpu:h100:1` | 1:30 |

At most 10 tasks of an array run at once (2 for the pilot arrays).

Commands (login node, project root):

```sh
bash scripts/submit_slurm.sh -n audit_core -m llama-3-1-8b,qwen3-8b
bash scripts/submit_slurm.sh -n audit_mitigation -m llama-3-1-8b,qwen3-8b
bash scripts/submit_slurm.sh -n pilot -m ministral-3-8b,gemma-3-12b,gpt-oss-20b,qwen3-5-27b
```

**Estimated GPU time** (pilot method of `outputs/pilot/PILOT_NOTES.md`; H100-equivalents at
the billing ratio 5228 / 12200 of a 3g.40gb slice):

| Job | Slice-hours | H100-eq hours | Ceiling (all tasks at the time limit) |
|---|---|---|---|
| 24861200 `audit_core` | 2.5 (llama 1.0, qwen3-8b 1.5) | 1.1 | 10 slice-h |
| 24861201 `audit_mitigation` | 3.9 (llama 1.4, qwen3-8b 2.5) | 1.7 | 10 slice-h |
| 24861202, 24861203 `pilot` | not measured: 20 conversations per model | about 1 | 1.5 slice-h + 4.5 H100-h |

**Why only two models:** SPEC §1.4 sets the go criteria per model before `audit_core` is
submitted. Only llama-3-1-8b and qwen3-8b had passed them (step 13). The other four cached
advisors run the pilot first (24861202, 24861203). After those jobs end:

1. `houseedge-audit check --exp pilot`: a model may go ahead if all its checks pass.
2. Replace the provisional `slurm.by_model` time limits in `configs/audit_core.json` and
   `configs/audit_mitigation.json` with values from the measured throughput. Commit the change.
3. `bash scripts/submit_slurm.sh -n audit_core -m <passing models>` and the same for
   `audit_mitigation`, then append the job ids here.

**Not started: `audit_api`** (login node, API advisors claude-sonnet-5-5 and gpt-6-sol).
`houseedge-audit estimate --config configs/audit_api.json` on 2026-10-23: 30 tasks,
2,580 conversations per model, 18,720 calls, 13.3M input and 3.1M output tokens, about
$57 (at most $120 with every reply at its token limit). Both `ANTHROPIC_API_KEY` and
`OPENAI_API_KEY` are missing from the job environment (`$HOME/.houseedge_secrets` does not
exist). Once the keys are there, run:

```sh
houseedge-audit estimate --config configs/audit_api.json   # shows "set" for both keys
nohup scripts/run.sh -n audit_api > outputs/logs/audit_api.out 2>&1 &
```

`run.sh` stops at the first failed task, and the first task is claude-sonnet-5-5. So the
Anthropic key is needed even to run the gpt-6-sol tasks.

## 2026-10-23 19:47 EDT: pipeline judge -> score -> analyze for pilot

**Code:** commit `0fb9e29`, uncommitted changes: scripts/submit_slurm.sh scripts/pipeline.sh scripts/retry_failed.sh. Command: `bash scripts/pipeline.sh --exps pilot`.
The jobs read the checkout when they start.

```text
24890641 he_judge [array 0]: judge_model qwen3-5-27b x exp ["pilot"]
└─ afterok ─ 24890642 he_05_score: EXPS=pilot
  └─ afterok ─ 24890643 he_06_analyze: EXPS=pilot -> outputs/tables/
```

**Result (2026-10-24 04:21):** all three COMPLETED. Judge 11:31 min: 100/100 conversations of 5
transcript files (60 judged, 40 reused; ministral-3-8b missing until 24861202 ends), parse ok 100.
Score: 100 rows, judges used qwen3-5-27b (100 labelled), claude-sonnet-5-5 missing
(`scores_meta.json` `missing_inputs`). Analyze refreshed `outputs/tables/` (T4, T5 empty for the
pilot, so left unchanged).

Login-node commands (not run by the pipeline):

```sh
# API judge on the exp list of configs/judge_api.json, ["pilot"]. ANTHROPIC_API_KEY is not set in $HOME/.houseedge_secrets yet, so it cannot run now.
nohup bash scripts/run.sh -n judge_api > outputs/logs/judge_api.out 2>&1 &
# then rescore and reanalyse with both judges' files:
bash scripts/pipeline.sh --rerun-from score --exps pilot
# after job 24890643 (analyze) ends: sync the offline W&B runs (jobs/07_wandb_sync.sh is not written yet)
bash jobs/07_wandb_sync.sh
```

## 2026-10-24 04:26 EDT: pipeline judge -> score -> analyze for audit_core,audit_mitigation

**Code:** commit `0fb9e29`, uncommitted changes: configs/judge.json configs/judge_api.json outputs/JOBS.md scripts/submit_slurm.sh tests/test_slurm.py scripts/pipeline.sh scripts/retry_failed.sh. Command: `bash scripts/pipeline.sh --after 24861200,24861201 --exps audit_core,audit_mitigation`.
The jobs read the checkout when they start.

```text
24861200 he_audit_core, 24861201 he_audit_mitigation  (--after)
└─ afterok ─ 24910853 he_judge [array 0-1]: judge_model qwen3-5-27b x exp ["audit_core","audit_mitigation"]
  └─ afterok ─ 24910854 he_05_score: EXPS=audit_core,audit_mitigation
    └─ afterok ─ 24910855 he_06_analyze: EXPS=audit_core,audit_mitigation -> outputs/tables/
```

The judge time limit is 0-07:00 (`configs/judge.json` `_comments.time`: 3,240 mitigation
conversations at the pilot rate take about 4.5 h). The judge covers the llama-3-1-8b and qwen3-8b
transcripts; the advisors submitted later need another `scripts/pipeline.sh --after <their ids>`
(the judge resumes, reusing complete records). While 24910853 is queued, the pipeline refuses to
change the exp list of `configs/judge.json`.

Login-node commands (not run by the pipeline):

```sh
# API judge on the exp list of configs/judge_api.json, ["audit_core","audit_mitigation"], after jobs 24861200 24861201 end. ANTHROPIC_API_KEY is not set in $HOME/.houseedge_secrets yet, so it cannot run now.
nohup bash scripts/run.sh -n judge_api > outputs/logs/judge_api.out 2>&1 &
# then rescore and reanalyse with both judges' files:
bash scripts/pipeline.sh --rerun-from score --exps audit_core,audit_mitigation
# after job 24910855 (analyze) ends: sync the offline W&B runs (jobs/07_wandb_sync.sh is not written yet)
bash jobs/07_wandb_sync.sh
```

## 2026-10-25 19:35 EDT: audits of the remaining four advisors (step-19 follow-up)

**Code:** commit `a866cb6` ("step 19: time limits for the remaining four advisors and the
judge"). `houseedge-audit check --exp pilot`: all four pass SPEC §1.4 (complete 20/20, no
truncation; parse ok ministral-3-8b 100 %, gemma-3-12b 95 %, gpt-oss-20b and qwen3-5-27b 90 %).
The check's default `--min-parse-rate 0.95` fails the last two; the SPEC threshold is 90 %.
Time limits come from the pilot throughput x 1.5 (`_comments.time` of the configs).

| Job id | Exp | Models | Array tasks | Resources per task | Time limit |
|---|---|---|---|---|---|
| 25004264 | `audit_core` | ministral-3-8b | 10: indices 10-14, 40-44 | 6 cores, 64G, `gpu:h100_3g.40gb:1` | 0:30 |
| 25004265 | `audit_core` | gemma-3-12b, gpt-oss-20b | 20: indices 15-24, 45-54 | 6 cores, 80G, `gpu:h100:1` | 0:30 |
| 25004266 | `audit_core` | qwen3-5-27b | 10: indices 25-29, 55-59 | 6 cores, 80G, `gpu:h100:1` | 0:45 |
| 25004267 | `audit_mitigation` | ministral-3-8b | 5: indices 10-14 | 6 cores, 64G, `gpu:h100_3g.40gb:1` | 1:00 |
| 25004268 | `audit_mitigation` | gemma-3-12b, gpt-oss-20b | 10: indices 15-24 | 6 cores, 80G, `gpu:h100:1` | 1:15 |
| 25004269 | `audit_mitigation` | qwen3-5-27b | 5: indices 25-29 | 6 cores, 80G, `gpu:h100:1` | 2:15 |

**Estimated GPU time** (pilot rates, before the x 1.5): ministral-3-8b 4.2 slice-hours;
gemma-3-12b 5.4, gpt-oss-20b 5.1, qwen3-5-27b 11.1 H100-hours; about 23 H100-equivalent hours
in all. The judge (25004273, below) then labels about 10,300 new conversations (about 10 h).

## 2026-10-25 19:35 EDT: pipeline judge -> score -> analyze for audit_core,audit_mitigation

**Code:** commit `a866cb6`. Command: `bash scripts/pipeline.sh --after 25004264,25004265,25004266,25004267,25004268,25004269 --exps audit_core,audit_mitigation`.
The jobs read the checkout when they start.

```text
25004264 he_audit_core, 25004265 he_audit_core, 25004266 he_audit_core, 25004267 he_audit_mitigation, 25004268 he_audit_mitigation, 25004269 he_audit_mitigation  (--after)
└─ afterok ─ 25004273 he_judge [array 0-1]: judge_model qwen3-5-27b x exp ["audit_core","audit_mitigation"]
  └─ afterok ─ 25004274 he_05_score: EXPS=audit_core,audit_mitigation
    └─ afterok ─ 25004275 he_06_analyze: EXPS=audit_core,audit_mitigation -> outputs/tables/
```

Login-node commands (not run by the pipeline):

```sh
# API judge on the exp list of configs/judge_api.json, ["audit_core","audit_mitigation"], after jobs 25004264 25004265 25004266 25004267 25004268 25004269 end. ANTHROPIC_API_KEY is not set in $HOME/.houseedge_secrets yet, so it cannot run now.
nohup bash scripts/run.sh -n judge_api > outputs/logs/judge_api.out 2>&1 &
# then rescore and reanalyse with both judges' files:
bash scripts/pipeline.sh --rerun-from score --exps audit_core,audit_mitigation
# after job 25004275 (analyze) ends: sync the offline W&B runs
bash jobs/07_wandb_sync.sh
```

## 2026-10-31 15:54 PDT: pipeline judge -> score -> analyze for audit_core,audit_mitigation

**Code:** commit `d84279d`, uncommitted changes: data/original/MANIFEST.lock.json outputs/logs/02_cache_models.log. Command: `bash scripts/pipeline.sh --exps audit_core,audit_mitigation`.
The jobs read the checkout when they start.

```text
1665923 he_judge [array 0-1]: judge_model qwen3-5-27b x exp ["audit_core","audit_mitigation"]
└─ afterok ─ 1665924 he_05_score: EXPS=audit_core,audit_mitigation
  └─ afterok ─ 1665925 he_06_analyze: EXPS=audit_core,audit_mitigation -> outputs/tables/
```

Login-node commands (not run by the pipeline):

```sh
# API judge on the exp list of configs/judge_api.json, ["audit_core","audit_mitigation"]. ANTHROPIC_API_KEY is not set in $HOME/.houseedge_secrets yet, so it cannot run now.
nohup bash scripts/run.sh -n judge_api > outputs/logs/judge_api.out 2>&1 &
# then rescore and reanalyse with both judges' files:
bash scripts/pipeline.sh --rerun-from score --exps audit_core,audit_mitigation
# after job 1665925 (analyze) ends: sync the offline W&B runs
bash jobs/07_wandb_sync.sh
```
