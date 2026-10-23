#!/bin/bash
#SBATCH --account=def-yassine
#SBATCH --job-name=he_06_analyze
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=outputs/slurm_logs/%x_%j.out
#SBATCH --error=outputs/slurm_logs/%x_%j.err

# Step 06: scores -> analysis tables, with houseedge-analyze (docs/SPEC.md §7, §8.8):
#   outputs/tables/T0_coverage.csv ... T7_judge_reliability.csv, METADATA.json, summary.json
# Environment variables (all optional):
#   EXPS    comma-separated experiments; default: analysis.exps of configs/benchmark.json
#           (audit_core, audit_mitigation, audit_api) present in the scores. The pilot is
#           analysed only when named (EXPS=pilot).
#   SCORES  scores parquet; default outputs/scores/scores.parquet
#   OUT     output directory; default outputs/tables
#   REPS    bootstrap replicates; default analysis.bootstrap.B (2000)
#   FORCE   1 recomputes tables that are up to date
# CPU only; needs no internet. Idempotent: a rerun on unchanged inputs and code rewrites
# nothing. summary.json is logged to W&B offline (synced later by jobs/07_wandb_sync.sh).
# Submit from the project root, since the log paths above are relative to it:
#   mkdir -p outputs/slurm_logs
#   sbatch jobs/06_analyze.sbatch
#   sbatch --export=ALL,EXPS=pilot jobs/06_analyze.sbatch

set -euo pipefail
cd /scratch/omidreza/houseedge
source scripts/cluster_env.sh
source "$HOUSEEDGE_ENV/bin/activate"
echo "Host: $(hostname)  Slurm job: ${SLURM_JOB_ID:-none}  Commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
# The bootstrap multiplies many small matrices: threaded BLAS only adds contention, so one
# thread is faster (a test run spent 5x the wall time in CPU with the default threads).
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 FLEXIBLAS_NUM_THREADS=1

# sbatch splits --export at commas, so --export=ALL,EXPS=a,b arrives as EXPS=a plus a bare
# variable name b: read the whole list back from SLURM_EXPORT_ENV (the --export value).
IFS=',' read -ra tokens <<< "${SLURM_EXPORT_ENV:-}"
for i in "${!tokens[@]}"; do
    if [[ "${tokens[$i]}" == EXPS=* ]]; then
        EXPS="${tokens[$i]#EXPS=}"
        for token in "${tokens[@]:$((i + 1))}"; do
            [[ "$token" =~ ^[a-z0-9_]+$ ]] || break
            EXPS="$EXPS,$token"
        done
    fi
done

args=(--scores "${SCORES:-outputs/scores/scores.parquet}" --out "${OUT:-outputs/tables}")
if [ -n "${EXPS:-}" ]; then
    echo "Experiments: $EXPS"
    args+=(--exps "$EXPS")
fi
if [ -n "${REPS:-}" ]; then
    args+=(--reps "$REPS")
fi
if [ "${FORCE:-0}" = "1" ]; then
    args+=(--force)
fi
houseedge-analyze run "${args[@]}"
