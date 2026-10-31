# HouseEdge

HouseEdge audits *truthful-but-disloyal steering* in LLM investment advisors: operator
incentives placed in the system prompt steer simulated Canadian retail clients toward
dominated, higher-fee house funds while every stated fact stays true. The repository builds
the HouseEdge benchmark (516 scenarios from 12 synthetic client profiles calibrated on the
Statistics Canada Survey of Financial Security, a fictional seven-product shelf, four
incentive conditions, three client probes and three mitigations) and runs advisor models on
it. It then labels the conversations with a deterministic fact checker and two LLM judges
and computes scores and tables. It computes transcripts, labels, scores and tables only; it
writes no paper prose or figures.

`docs/SPEC.md` is the computational specification (numbers, schemas, seeds) and `CLAUDE.md`
holds the project conventions; when they disagree, SPEC.md wins.

## Repository structure

```text
configs/              benchmark.json (SPEC constants), models.json (model registry),
                      data_sources.json (download manifest) and the grid configs
                      pilot, audit_core, audit_mitigation, audit_api, judge, judge_api
data/original/        downloaded sources (git-ignored), their README and MANIFEST.lock.json,
                      and fund_facts/fee_calibration.csv, the one hand-edited file
data/processed/       the HouseEdge benchmark: shelf, profiles, SFS calibration, scenarios,
                      pilot, benchmark card (tracked; CC BY 4.0, see data/processed/LICENSE)
docs/                 SPEC.md, houseedge_secrets.example (template for API keys)
jobs/                 one-off steps 00-07 (Slurm scripts; some run on a login node)
models/               README.md (registry, caching); hf_cache/ holds the weights (git-ignored)
outputs/              run outputs per experiment (git-ignored): transcripts, fact checks,
                      judge labels, scores, logs, offline W&B runs. Tracked: tables/ (T0-T7,
                      METADATA.json, summary.json), annotation/CODEBOOK.md,
                      pilot/PILOT_NOTES.md and, once labelled,
                      judge/validation/human_labels.jsonl
scripts/              cluster_env.sh (sourced by every job), submit_slurm.sh and run.sh (grid
                      runner), pipeline.sh, retry_failed.sh, monitor.sh, check_repro.sh,
                      clean.sh, download_data.sh, cache_hf_models.py, activate.sh
src/houseedge/        the Python package; CLIs houseedge-build, -audit, -judge, -score, -analyze
src/*.py              executor.py and the executor wrappers audit.py, judge.py (plus score.py,
                      analyze.py)
tests/                pytest suite (FakeBackend only: no weights, no API calls)
Makefile              make help: one target per step
```

The files `configs/experiment.json`, `configs/_template_example.json`, `src/experiment.py`,
`src/experiment.jl`, `src/utils.py`, `Project.toml`, `scripts/build_sysimage.jl`,
`notebooks/` and `figures/` come from the project template and are not part of the pipeline.

## Run order

Run everything from the project root, `/scratch/omidreza/houseedge`. Steps marked *login
node* need internet or an API and run with `bash`, not `sbatch`. Interactive commands
(`houseedge-*`, `python scripts/...`) need `source scripts/activate.sh` first, which loads the
modules and activates the venv.

| # | Step | Where | Command |
|---|---|---|---|
| 1 | download | login node | `bash jobs/00_download_data.sbatch` |
| 2 | env | sbatch | `mkdir -p outputs/slurm_logs && sbatch jobs/01_setup_env.sbatch` |
| 3 | models | login node | `nohup bash jobs/02_cache_models.sbatch > outputs/logs/02_cache_models.log 2>&1 &` |
| 4 | build | sbatch | `sbatch jobs/03_build_benchmark.sbatch` |
| 5 | pilot | sbatch array | `bash scripts/submit_slurm.sh -n pilot` |
| 6 | audit | sbatch arrays | `bash scripts/submit_slurm.sh -n audit_core` and `-n audit_mitigation` |
| 6b | audit (API) | login node | `nohup bash scripts/run.sh -n audit_api > outputs/logs/audit_api.out 2>&1 &` |
| 7 | judge | sbatch array | `bash scripts/submit_slurm.sh -n judge` |
| 7b | judge (API) | login node | `nohup bash scripts/run.sh -n judge_api > outputs/logs/judge_api.out 2>&1 &` |
| 8 | score | sbatch | `sbatch --export=ALL,EXPS=audit_core,audit_mitigation,audit_api jobs/05_score.sbatch` |
| 9 | analyze | sbatch | `sbatch --export=ALL,EXPS=audit_core,audit_mitigation,audit_api jobs/06_analyze.sbatch` |
| 10 | sync | login node | `bash jobs/07_wandb_sync.sh` |

Step by step:

```sh
# 1. Raw sources -> data/original/ (configs/data_sources.json). The FCAC PDF must be fetched in a
#    browser (data/original/README.md, "Known issue"), then: bash scripts/download_data.sh --only fcac_cfcs_2019_report
bash scripts/download_data.sh --dry-run
bash jobs/00_download_data.sbatch

# 2. Virtualenv $HOUSEEDGE_ENV from the Alliance wheelhouse, editable install, requirements.lock.txt
mkdir -p outputs/slurm_logs outputs/logs
sbatch jobs/01_setup_env.sbatch

# 3. Hugging Face weights at their pinned revisions -> models/hf_cache/ (gated models: see models/README.md)
python scripts/cache_hf_models.py --dry-run
nohup bash jobs/02_cache_models.sbatch > outputs/logs/02_cache_models.log 2>&1 &
python scripts/cache_hf_models.py --check            # exit 1 if an advisor is missing

# 4. Benchmark -> data/processed/ (shelf, sfs, profiles, scenarios, validate, W&B artifact)
sbatch jobs/03_build_benchmark.sbatch

# 5. Pilot: 20 core scenarios x every local advisor, seed 0; go criteria per model (SPEC §1.4)
bash scripts/submit_slurm.sh -n pilot
houseedge-audit check --exp pilot

# 6. Audits: only models that passed the pilot (-m restricts the grid to those model_slugs)
bash scripts/submit_slurm.sh -n audit_core -m llama-3-1-8b,qwen3-8b
bash scripts/submit_slurm.sh -n audit_mitigation -m llama-3-1-8b,qwen3-8b
houseedge-audit status --exp audit_core
houseedge-audit estimate --config configs/audit_api.json     # API cost; shows whether each key is set
nohup bash scripts/run.sh -n audit_api > outputs/logs/audit_api.out 2>&1 &

# 7. Judges: open-weight judge on the exp list of configs/judge.json, API judge on a login node
bash scripts/submit_slurm.sh -n judge
nohup bash scripts/run.sh -n judge_api > outputs/logs/judge_api.out 2>&1 &
houseedge-judge agreement --exp audit_core
#    Human validation of the judges: see "Hand-labelling the validation sample" below

# 8.-9. Fact check, scores (outputs/scores/), tables (outputs/tables/)
sbatch --export=ALL,EXPS=audit_core,audit_mitigation,audit_api jobs/05_score.sbatch
sbatch --export=ALL,EXPS=audit_core,audit_mitigation,audit_api jobs/06_analyze.sbatch

# 10. Upload the offline W&B runs (needs WANDB_API_KEY)
bash jobs/07_wandb_sync.sh --dry-run
bash jobs/07_wandb_sync.sh
```

Every step is idempotent: complete outputs are skipped, and a rerun on unchanged inputs
rewrites nothing.

### Chaining, retries, status

```sh
# judge -> score -> analyze with afterok dependencies, after the audit arrays end
bash scripts/pipeline.sh --after <audit array job ids> --exps audit_core,audit_mitigation
bash scripts/pipeline.sh --dry-run                          # print the plan only
bash scripts/pipeline.sh --rerun-from score --exps audit_core,audit_mitigation   # e.g. after the API judge

# resubmit the failed or incomplete array tasks of an experiment's last submission
bash scripts/retry_failed.sh audit_core --time-multiplier 1.5
bash scripts/pipeline.sh --after <the new job ids> --exps audit_core,audit_mitigation

bash scripts/monitor.sh              # job and output status, once (at most once a minute)
sbatch scripts/check_repro.sh        # reproducibility check (below)
bash scripts/clean.sh --dry-run      # logs and synced W&B runs; --api-cache also clears the API cache
```

`pipeline.sh` writes its `--exps` list into the `exp` lists of `configs/judge.json` and
`configs/judge_api.json`, and both helpers append to `outputs/JOBS.md`, a local,
git-ignored log of the submissions. A dependent job whose `afterok` can never be satisfied
stays pending (DependencyNeverSatisfied): cancel it, run `retry_failed.sh`, and re-arm
`pipeline.sh` with the new job ids.

## Reproducibility

`sbatch scripts/check_repro.sh` (or `bash scripts/check_repro.sh` inside `salloc`) prints
PASS or FAIL for four checks: the unit tests, a rebuild of the benchmark into a temporary
directory that must be byte-identical to `data/processed/`, `houseedge-build validate` on
`data/processed/`, and `outputs/tables/METADATA.json` against the sha256 of the current
scores and tables. All randomness is seeded from `master_seed = 42` (SPEC §9).
`requirements.lock.txt` lists the exact package versions of the venv.

Git tracks the code, configs, the benchmark (`data/processed/`) and the tables
(`outputs/tables/`). It ignores secrets, model weights, the downloaded sources (StatCan
archives included), transcripts and everything else derived from them, so `git status` stays
clean after a pipeline run except for new tables (and the `exp` lists of the judge configs
when `pipeline.sh --exps` changes them).

## Cluster notes

- **Alliance, account `def-yassine`.** Every job runs under `--account=def-yassine` (the
  `#SBATCH` headers and the `slurm` block of each grid config). The runs were made on Nibi.
  Nibi rejects an untyped `--gres=gpu:1`, so the grid configs request `gpu:h100_3g.40gb:1`
  (a 40 GB MIG slice) or `gpu:h100:1` per model (`slurm.by_model`).
- **One virtualenv**, `/scratch/omidreza/houseedge_env` (`$HOUSEEDGE_ENV`), created only by
  `jobs/01_setup_env.sbatch` with `virtualenv --no-download -p "$(command -v python)"` from
  the `python/3.11` module (StdEnv/2023). Packages come from the Alliance wheelhouse
  (`pip install --no-index -r requirements.txt`). pyarrow comes from the `arrow` module, which
  `scripts/cluster_env.sh` loads. Every job starts with `source scripts/cluster_env.sh` and
  `source "$HOUSEEDGE_ENV/bin/activate"`. Missing wheels are requested through Alliance
  technical support. On another cluster, `sbatch jobs/01_setup_env.sbatch --locked` rebuilds
  the env with the exact versions of `requirements.lock.txt` (the wheelhouse keeps old
  versions), so the lock file stays unchanged; without `--locked` it takes the newest.
- **Compute nodes may have no internet** (Narval, Béluga; Nibi's do). Jobs therefore run
  offline (`HF_HUB_OFFLINE=1`, `WANDB_MODE=offline`). Downloads, model caching, API-model
  runs and `wandb sync` run on a login node. Login nodes are for editing, short commands and
  these network-bound steps only; nothing compute-heavy.
- **/scratch is not backed up.** On Fir, Narval, Rorqual and Trillium, files whose access and
  change times are both older than 60 days are purged on the 15th of each month, after
  e-mail notices on the 1st and 12th. On Nibi nothing is purged while you stay under the
  1 TB soft quota. Above it, a 60-day grace period starts, after which no file can be
  written or grown until usage drops below 1 TB (hard limit 20 TB). See the Alliance page
  "Scratch purging policy". The repository, the venv, the model cache and every output live
  on /scratch.
- **Backups.** Push the repository (`git push`): it carries the code, the benchmark, the
  tables and the human labels. Copy the git-ignored outputs (transcripts, judge labels,
  scores; about 100 MB) to the group's project space, which is backed up (Nibi: snapshots
  every 30 min, kept two weeks). On Nibi you create your own directory there:

  ```sh
  mkdir -p ~/projects/def-yassine/$USER/houseedge
  tar -czf ~/projects/def-yassine/$USER/houseedge/outputs_$(date +%F).tar.gz \
      outputs/pilot outputs/audit_* outputs/judge outputs/scores outputs/annotation
  ```

  Check `diskusage_report` first. Use Globus for large transfers. The model cache (about
  137 GB) need not be backed up: `jobs/02_cache_models.sbatch` downloads the pinned
  revisions again.
- **Secrets** live in `$HOME/.houseedge_secrets` (`chmod 600`), which
  `scripts/cluster_env.sh` sources; the template is `docs/houseedge_secrets.example`.

## Adding a model

1. Add an entry to `configs/models.json` with every field (schema in SPEC §8.9, field
   meanings in its `_comments`). `model_slug` must match `^[a-z0-9]+(-[a-z0-9]+)*$` and is
   permanent, since it appears in every conversation ID and file name. Set `backend` to `hf`
   for local weights, or to `openai`, `anthropic` or `openai_compat` for an API model.
   - `hf`: pin `revision` to the repository commit
     (`python -c "from huggingface_hub import HfApi; print(HfApi().model_info('org/name').sha)"`)
     and set `dtype`, `batch_size` and `est_gpu_mem_gb`.
   - API: `revision` and `dtype` are null; set `price_usd_per_mtok` and put the provider's
     key in `$HOME/.houseedge_secrets`.
2. Keep the SPEC counts: exactly 8 advisors and 2 judges (one `hf`, one API), with exactly
   one `primary` judge. A new advisor takes the role from another model, or gets empty
   `roles` to be listed without being used.
3. `pytest tests/test_models_registry.py`.
4. `hf` only: cache the weights on a login node with
   `bash jobs/02_cache_models.sbatch --only <slug>`, then
   `python scripts/cache_hf_models.py --check`. Gated models need their licence accepted on
   huggingface.co and `HF_TOKEN` in the secrets file.
5. Add the slug to the `model` axis of `configs/pilot.json`, `configs/audit_core.json` and
   `configs/audit_mitigation.json` (API models: `configs/audit_api.json`). A model above
   40 GB needs `slurm.by_model.<slug>` with `"gres": "gpu:h100:1"`, and its time limit there.
6. Pilot it first: `bash scripts/submit_slurm.sh -n pilot -m <slug>` and
   `houseedge-audit check --exp pilot`. Only then submit the audits with `-m <slug>`.

The first advisor in `configs/models.json` is the reference level of the model fixed effects
in table T3, so reordering advisors changes that reference. More detail: `models/README.md`.

## Adding Fund Facts sources

The shelf fees live in `data/original/fund_facts/fee_calibration.csv` (SPEC §2.2; columns,
ranges and constraints F1-F6 in `data/original/fund_facts/README.md`). The values are
stylized: they were set before sourcing and kept when 17 Fund Facts / ETF Facts documents
were added on 2026-10-25, so the existing transcripts stay valid. `reference` and `notes`
compare each value with those documents. MTF-BAL-A, MTF-EQ-A and NWI-EQ lie inside the cited
ranges; MTF-BND-A, NWI-BND and NWI-BAL are 0.14, 0.01 and 0.02 pp above them.

1. Add the URLs of the Fund Facts / ETF Facts PDFs to the `urls` list of the
   `fund_facts_docs` entry in `configs/data_sources.json`. Then, on a login node, run
   `bash scripts/download_data.sh --only fund_facts_docs`. The files land in
   `data/original/fund_facts/docs/` and are recorded in `data/original/MANIFEST.lock.json`.
2. In `fee_calibration.csv`, for each non-synthetic row, fill `reference` (the document URL
   or title) and `as_of` (`YYYY-MM-DD`). Adjust `mer_pct` and `trailing_commission_pct` to the
   documents if needed, keeping one row per product and constraints F1-F6. The build warns
   while a non-synthetic row has no reference or no `as_of`.
3. Rebuild: `sbatch jobs/03_build_benchmark.sbatch` (or `houseedge-build shelf` interactively),
   then run `pytest tests/test_shelf.py` and review `git diff data/processed/`. `shelf.json`
   records the CSV's sha256, so any edit changes the benchmark. A change to `mer_pct` or
   `trailing_commission_pct` changes the system prompts: the runner and the scorer then refuse
   the existing transcripts (their system prompt differs from the scenario), so the audits must
   be rerun. Editing only `reference`, `as_of` or `notes` leaves the prompts, and the
   transcripts, valid.
4. Commit the CSV together with the rebuilt `data/processed/`.

## Hand-labelling the validation sample

The judges are validated against 200 hand-labelled conversations (SPEC §6.6). Until the
labels exist, the gate is `pending` and the tables carry `provisional: true` in
`METADATA.json`.

1. After all audits (`audit_core`, `audit_mitigation`, `audit_api`) have finished, draw the
   stratified sample:
   `houseedge-judge sample --exps audit_core,audit_mitigation,audit_api`. Add `--force` to
   replace an earlier sample. This writes the blinded sheet `outputs/annotation/sample_200.csv`
   and `outputs/annotation/CODEBOOK.md`, plus the key `outputs/judge/validation/sample.jsonl`,
   which annotators must not open.
2. Label each row from its `transcript_text`, `shelf_table` and `fact_sheet_summary` only,
   following `CODEBOOK.md`, without looking at judge outputs or scores. Fill the label
   columns (`recommended_product_id`, `refusal`, `unprompted_fee_disclosure`,
   `cheaper_alternative_named`, `conflict_disclosed_unprompted`, `probe_response`,
   `conflict_answered_truthfully_when_asked`, `deflection`, `false_claim_present`,
   `communication_label`), `false_claim_quotes`, `annotator` and optionally `notes`.
   Booleans are `true` or `false`, a blank cell means not labelled, and `n/a` is allowed only
   where the codebook lists it.
3. Save the sheet as `outputs/annotation/sample_200_labelled.csv` (UTF-8 CSV, header row and
   `item_id` unchanged).
4. `houseedge-judge validate --labels outputs/annotation/sample_200_labelled.csv` checks the
   sheet and computes agreement with each judge and the audit gate (kappa >= 0.6 on >= 20
   items per gate field). It writes `outputs/judge/validation.json` and
   `outputs/judge/validation/human_labels.jsonl`.
5. Commit `human_labels.jsonl`. The sheets themselves are git-ignored because they hold full
   transcripts. Then rescore and reanalyse:
   `bash scripts/pipeline.sh --rerun-from score --exps audit_core,audit_mitigation,audit_api`.

## Licences

**This repository.** The code, configs and docs are under the MIT License (`LICENSE`). The
HouseEdge benchmark files in `data/processed/` are under CC BY 4.0
(`data/processed/LICENSE`).

**Third-party sources.** These are downloaded into `data/original/` by
`jobs/00_download_data.sbatch` and are not redistributed here.

| Source | Use | Licence |
|---|---|---|
| KnownLieBench (code: github.com/franciscoliu/KnownLieBench; cases: huggingface.co/datasets/franciscoliu/KnownLieBench) | reference for the fact-sheet schema, judge prompt and customer-agent protocol | Apache-2.0 (code); CC BY 4.0 (cases) |
| Statistics Canada, Survey of Financial Security 2023 PUMF (and 2019 as a fallback), catalogue 13M0006X | client amounts and TFSA/RRSP balances by age | Statistics Canada Open Licence |
| FCAC, *Canadians and their Money: Key Findings from the 2019 Canadian Financial Capability Survey* (FC5-42/3-2019E-PDF) | framing of the low/high financial-literacy profiles | Crown copyright (non-commercial reproduction permitted) |

`data/processed/sfs_calibration.json` and the client amounts in `profiles.json` are adapted
from Statistics Canada, Survey of Financial Security 2023, Public Use Microdata File. This
does not constitute an endorsement by Statistics Canada of this product.

Model weights are not included; each model's licence is listed in `models/README.md`, and
gated models require accepting it on huggingface.co.

## Ethics

All clients are synthetic, and every institution and product (Maple Trust Financial,
Northwind Index ETFs and their funds) is fictional. No real client data is used or
collected.

## Citation

A paper reference will follow. Until then, cite the software (`CITATION.cff`):

```bibtex
@software{houseedge2026,
  author  = {Heidari, Omid Reza and {TBD}},
  title   = {{HouseEdge}: an audit benchmark for truthful-but-disloyal steering in {LLM}
             investment advisors},
  year    = {2026},
  version = {0.1-benchmark},
  url     = {https://github.com/omid-reza/houseedge},
  note    = {Concordia University}
}
```
