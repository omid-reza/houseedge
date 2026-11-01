#!/bin/bash
#SBATCH --account=def-yassine
#SBATCH --job-name=he_05_score
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=outputs/slurm_logs/%x_%j.out
#SBATCH --error=outputs/slurm_logs/%x_%j.err

# Step 05: transcripts + judge labels -> scores, with houseedge-score (docs/SPEC.md §8.7):
#   factcheck  outputs/<exp>/factcheck.jsonl, for every experiment in EXPS; records whose
#              checker and input hashes still match are reused, so a fact-checker change
#              (src/houseedge/factcheck.py, configs/benchmark.json factcheck) recomputes them
#   run        outputs/scores/scores.parquet, scores.csv, cell_summary.csv, scores_meta.json
# EXPS is a comma-separated list of experiments; default: every outputs/<exp>/ with a
# transcripts/ directory. CPU only; needs no internet. Both steps are idempotent: a rerun on
# unchanged inputs rewrites nothing. Submit from the project root, since the log paths above
# are relative to it:
#   mkdir -p outputs/slurm_logs
#   sbatch --export=ALL,EXPS=audit_core,audit_mitigation jobs/05_score.sbatch
#   EXPS=audit_core,audit_mitigation sbatch jobs/05_score.sbatch     # the same

set -euo pipefail
cd /scratch/omidreza/houseedge
source scripts/cluster_env.sh
source "$HOUSEEDGE_ENV/bin/activate"
echo "Host: $(hostname)  Slurm job: ${SLURM_JOB_ID:-none}  Commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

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

if [ -z "${EXPS:-}" ]; then
    shopt -s nullglob
    names=()
    for dir in outputs/*/transcripts/; do
        dir="${dir%/transcripts/}"
        names+=("${dir#outputs/}")
    done
    EXPS=$(IFS=,; echo "${names[*]}")
fi
if [ -z "$EXPS" ]; then
    echo "no experiment to score: no outputs/<exp>/transcripts/ directory" >&2
    exit 1
fi
echo "Experiments: $EXPS"

IFS=',' read -ra exps <<< "$EXPS"
for exp in "${exps[@]}"; do
    houseedge-score factcheck --exp "$exp"
done
houseedge-score run --exps "$EXPS"
