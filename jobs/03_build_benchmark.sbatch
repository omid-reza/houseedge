#!/bin/bash
#SBATCH --account=def-yassine
#SBATCH --job-name=he_03_build
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=outputs/slurm_logs/%x_%j.out
#SBATCH --error=outputs/slurm_logs/%x_%j.err

# Step 03: build the HouseEdge benchmark into data/processed/ with houseedge-build:
#   shelf      shelf.json, shelf_preview.md        (configs/benchmark.json + fee_calibration.csv)
#   sfs        sfs_calibration.json                (SFS PUMF in data/original/statcan_sfs/)
#   profiles   profiles.json, profiles_preview.md
#   scenarios  scenarios.jsonl, pilot.jsonl, BENCHMARK_CARD.md
#   validate   counts 144 / 48 / 324 / 20, ids, best-interest products, system prompts
#   log-artifact  data/processed/* as the W&B artifact "benchmark" (offline run in
#              outputs/wandb; upload with bash jobs/07_wandb_sync.sh on a login node)
# Every step is idempotent and leaves files whose content would not change untouched.
# Needs no internet. Submit from the project root, since the log paths above are relative
# to it:
#   mkdir -p outputs/slurm_logs && sbatch jobs/03_build_benchmark.sbatch

set -euo pipefail
cd /scratch/omidreza/houseedge
source scripts/cluster_env.sh
source "$HOUSEEDGE_ENV/bin/activate"
echo "Host: $(hostname)  Slurm job: ${SLURM_JOB_ID:-none}  Commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"

houseedge-build shelf
houseedge-build sfs
houseedge-build profiles
houseedge-build scenarios
houseedge-build validate
houseedge-build log-artifact
