#!/bin/bash
#SBATCH --account=def-yassine
#SBATCH --job-name=he_02_models
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=outputs/slurm_logs/%x_%j.out
#SBATCH --error=outputs/slurm_logs/%x_%j.err

# Step 02: cache the Hugging Face weights listed in configs/models.json into
# models/hf_cache/ (scripts/cache_hf_models.py; arguments are passed through):
#   bash jobs/02_cache_models.sbatch [--only SLUG] [--dry-run] [--check]
# Complete models are skipped, so re-running only fetches what is missing.
#
# Needs internet. On clusters whose compute nodes have none (Narval, Béluga), run it on a
# login node:
#   nohup bash jobs/02_cache_models.sbatch > outputs/logs/02_cache_models.log 2>&1 &
# The Alliance Hugging Face docs ask for model downloads on a login node on every cluster
# (no idle compute while waiting on the network), so prefer that even where sbatch would
# work (Nibi: all nodes have internet). For sbatch, submit from the project root, since
# the log paths above are relative to it:
#   mkdir -p outputs/slurm_logs && sbatch jobs/02_cache_models.sbatch
#
# Gated models (Llama, Gemma) need the licence accepted on huggingface.co first, and
# HF_TOKEN in $HOME/.houseedge_secrets (template: docs/houseedge_secrets.example).

set -euo pipefail
cd /scratch/omidreza/houseedge
source scripts/cluster_env.sh

# This job downloads: lift the offline settings of scripts/cluster_env.sh for it only
export HF_HUB_OFFLINE=0
export TRANSFORMERS_OFFLINE=0
# hf_xet downloads fail on Alliance systems (Alliance Huggingface docs)
export HF_HUB_DISABLE_XET=1

source "$HOUSEEDGE_ENV/bin/activate"
echo "Host: $(hostname)  Slurm job: ${SLURM_JOB_ID:-none}  Cache: $HF_HUB_CACHE"
python scripts/cache_hf_models.py "$@"
