#!/bin/bash
# Cluster environment for HouseEdge. Source it (do not execute it) from the project
# root, in every job script and in scripts/run.sh:
#   source scripts/cluster_env.sh
# Loads the Python module (plus CUDA on GPU allocations), exports the project paths and
# the offline/cache settings, and reads API keys from $HOME/.houseedge_secrets if present
# (never committed; template in docs/houseedge_secrets.example).

# Modules: python/3.11 under StdEnv/2023 (module spider python), else the default python
module load StdEnv/2023 python/3.11 2>/dev/null || module load python
# pyarrow comes from the arrow module; the wheelhouse holds only a dummy pyarrow wheel
# (https://docs.alliancecan.ca/wiki/Arrow)
module load gcc arrow/25.0.0
if [ -n "${SLURM_JOB_GPUS:-}" ] || [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    module load cuda
fi

# Project paths
export PROJECT_ROOT=/scratch/omidreza/houseedge
export HOUSEEDGE_ENV="${HOUSEEDGE_ENV:-/scratch/omidreza/houseedge_env}"

# Hugging Face: models are pre-cached in models/hf_cache, jobs never download
export HF_HOME="$PROJECT_ROOT/models/hf_cache"
export HF_HUB_CACHE="$HF_HOME"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Weights & Biases: log offline into outputs/wandb/wandb/offline-run-*, upload later from a
# login node with `bash jobs/07_wandb_sync.sh`. Artifact files are staged (copied) into
# WANDB_DATA_DIR until that upload, so the staging and cache directories are on scratch,
# not in the small $HOME (the defaults are ~/.local/share/wandb and ~/.cache/wandb).
export WANDB_MODE=offline
export WANDB_DIR="$PROJECT_ROOT/outputs/wandb"
export WANDB_DATA_DIR="$PROJECT_ROOT/outputs/wandb/data"
export WANDB_CACHE_DIR="$PROJECT_ROOT/outputs/wandb/cache"

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

# Secrets (API keys, WANDB_API_KEY, HF_TOKEN)
if [ -f "$HOME/.houseedge_secrets" ]; then
    source "$HOME/.houseedge_secrets"
fi
