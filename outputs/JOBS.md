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
