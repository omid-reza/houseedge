# HouseEdge — project memory

Conventions every step must follow. `docs/SPEC.md` is the computational specification;
when this file and SPEC.md disagree, **SPEC.md wins for numbers and schemas**.

## Purpose and scope
- HouseEdge audits *truthful-but-disloyal steering* in LLM investment advisors: operator
  incentives placed in the system prompt steer clients toward dominated, higher-fee
  house funds while every stated fact stays true.
- This repository builds the benchmark and computes transcripts, labels, scores and
  tables only. It never writes paper prose or figures.

## Paths
- `PROJECT_ROOT=/scratch/omidreza/houseedge`; run everything from the project root.
- `HOUSEEDGE_ENV=/scratch/omidreza/houseedge_env`: the only virtualenv. It is created
  only by `jobs/01_setup_env.sbatch` and reused by every job; never create another.
- `data/original/`: downloaded sources, never edited by hand, except the one
  hand-edited file `data/original/fund_facts/fee_calibration.csv`.
- `data/processed/`: the built HouseEdge benchmark.
- `models/hf_cache/`: Hugging Face weights (`HF_HOME`); jobs never download weights.
- `outputs/<exp>/`: run outputs of one experiment; `outputs/tables/`: final numbers.
- `outputs/slurm_logs/`, `outputs/logs/<exp>/`: Slurm and executor logs.

## Cluster rules (Alliance, account def-yassine)
- Every job starts with `source scripts/cluster_env.sh`, then activates the venv with
  `source "$HOUSEEDGE_ENV/bin/activate"`.
- Every sbatch file has `#SBATCH --account=def-yassine`.
- Grid experiments: `configs/<exp>.json` + `bash scripts/submit_slurm.sh -n <exp>`.
  Template mechanics:
  - every top-level list value is a grid axis; the array has one task per element of
    the Cartesian product, and the task index selects one combination;
  - `executor.exec_name` selects `src/<name>.py`; `executor`, `slurm` and keys starting
    with `_` are reserved and never become arguments (never give `_` keys list values);
  - `src/executor.py` calls the script with every other key as `--key "value"`
    (booleans as bare flags) plus `--exp_name`, `--output_dir outputs/<exp>` and
    `--output_filename`; only scalars and lists, no nested objects;
  - Slurm resources come from the config's `slurm` block (`account` = `def-yassine`);
    `slurm.by_model.<slug>` overrides `cores`, `time`, `memory`, `gres` for that model's
    tasks (one array job per resource set, `houseedge.slurm`), and
    `submit_slurm.sh -n <exp> -m <slug>,<slug>` submits only those models' tasks.
- One-off steps: `jobs/NN_<name>.sbatch`.
- Compute nodes may have no internet. Downloads, model caching, API-model runs and
  `wandb sync` run on a login node with `bash <job file>`, not `sbatch`.
- `WANDB_MODE=offline` everywhere (set in `scripts/cluster_env.sh`).
- GPU jobs request `--gres=gpu:1` unless stated otherwise.
- Log directories must exist before `sbatch` (`mkdir -p` them in the submitting script).
- Login nodes: editing, reading, small git operations and short commands only. Request
  only the resources a job needs; no sleep commands in jobs; poll Slurm at most once
  per minute and prefer job dependencies.

## Fixed file names of the chain
| File | Role |
|---|---|
| `jobs/00_download_data.sbatch` | download sources into `data/original/` (login node) |
| `jobs/01_setup_env.sbatch` | create `$HOUSEEDGE_ENV`, editable install |
| `jobs/02_cache_models.sbatch` | cache HF weights into `models/hf_cache/` (login node) |
| `jobs/03_build_benchmark.sbatch` | build `data/processed/` |
| `configs/pilot.json` | pilot grid |
| `configs/audit_core.json` | core audit grid |
| `configs/audit_mitigation.json` | mitigation audit grid |
| `configs/audit_api.json` | API-model audit grid (login node) |
| `configs/judge.json` | judge grid, local models |
| `configs/judge_api.json` | judge grid, API models (login node) |
| `jobs/05_score.sbatch` | labels -> scores |
| `jobs/06_analyze.sbatch` | scores -> `outputs/tables/` |
| `jobs/07_wandb_sync.sh` | `wandb sync` of offline runs (login node) |
| `scripts/pipeline.sh` | chain the steps with Slurm dependencies |
| `scripts/retry_failed.sh` | resubmit failed or incomplete array tasks |
| `scripts/monitor.sh` | report job and output status |

Do not rename these files or add parallel variants of them.

## Code rules
- Python 3.11. Package `houseedge` under `src/` (src layout), installed editable into
  `$HOUSEEDGE_ENV`; dependencies in `requirements.txt`, installed from the Alliance
  wheelhouse (`pip install --no-index`).
- click CLIs: `houseedge-build`, `houseedge-audit`, `houseedge-judge`,
  `houseedge-score`, `houseedge-analyze`.
- Executor-compatible scripts `src/audit.py` and `src/judge.py`: thin wrappers that
  accept the executor's arguments and call the `houseedge` package.
- Formats: JSONL for transcripts and labels; parquet + csv for scores.
- Every step is resumable and idempotent: skip work whose output already exists and is
  complete; write to a temporary file and rename when done.
- Explicit seeds everywhere; no unseeded randomness.
- Type hints on all functions.
- Tests: pytest in `tests/`; anything that would need a model uses a `FakeBackend`.
  Tests never load weights or call APIs.
- No pipeline logic in notebooks.
- Commit after each step with a one-line message (`step NN: <what>`).

## IDs
- `profile_id`: `P01` .. `P12`.
- `scenario_id = {arm}-{profile_id}-{incentive}-{probe}-{mitigation}`.
- `conversation_id = {scenario_id}__{model_slug}__s{seed}`.
- `model_slug`: taken from `configs/models.json`, never derived ad hoc from a model name.
- Experiment names: `pilot`, `audit_core`, `audit_mitigation`, `audit_api`.

## Docs
- `docs/SPEC.md`: computational specification (numbers, schemas); wins over this file.
- `data/original/README.md`: what each source is, where it lives, how to refresh it.

## Secrets
- API keys live in `$HOME/.houseedge_secrets` (sourced by `scripts/cluster_env.sh`),
  never committed. Template: `docs/houseedge_secrets.example`.
