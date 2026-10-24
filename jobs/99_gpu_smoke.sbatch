#!/bin/bash
#SBATCH --account=def-yassine
#SBATCH --job-name=he_99_smoke
#SBATCH --time=00:20:00
#SBATCH --gpus=h100_3g.40gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=outputs/slurm_logs/%x_%j.out
#SBATCH --error=outputs/slurm_logs/%x_%j.err

# GPU smoke test of the model backends (houseedge.backends):
#   1. the tests marked gpu (tiny random model on CUDA, no weights loaded);
#   2. houseedge-audit smoke: a 2-turn chat (pilot scenarios, batch of 4) with one cached
#      advisor, printing load time, replies, token counts and tokens/s.
# The model is the first argument, by default the cached hf advisor with the smallest
# est_gpu_mem_gb in configs/models.json. Needs no internet (weights in models/hf_cache).
# With a command after `--`, the job runs that command instead of steps 1 and 2 (a short GPU
# check of another command; the model argument is then only printed), e.g. the W&B check
# of step 21:
#   sbatch jobs/99_gpu_smoke.sbatch llama-3-1-8b -- houseedge-audit run --exp wandb_check \
#       --arm pilot --model llama-3-1-8b --seed 0 --limit 2 --output_dir outputs/logs/wandb_check
# Nibi rejects GPU requests without a type. An 8B model in bf16 plus the KV cache of 4
# conversations needs ~20 GB, under half an H100, so the job asks for a 3g.40gb MIG
# instance (docs: Nibi, Multi-Instance GPU); a 27B advisor needs --gpus=h100:1 instead.
# Submit from the project root, since the log paths above are relative to it:
#   mkdir -p outputs/slurm_logs && sbatch jobs/99_gpu_smoke.sbatch [MODEL_SLUG] [-- COMMAND ...]

set -euo pipefail
cd /scratch/omidreza/houseedge
source scripts/cluster_env.sh
source "$HOUSEEDGE_ENV/bin/activate"

MODEL=""
if [ $# -gt 0 ] && [ "$1" != "--" ]; then
    MODEL="$1"
    shift
fi
COMMAND=()
if [ $# -gt 0 ]; then
    [ "$1" = "--" ] || { echo "usage: sbatch jobs/99_gpu_smoke.sbatch [MODEL_SLUG] [-- COMMAND ...]" >&2; exit 2; }
    shift
    COMMAND=("$@")
fi
MODEL="${MODEL:-$(python -c 'from houseedge.backends import smallest_cached_advisor; print(smallest_cached_advisor())')}"
echo "Host: $(hostname)  Slurm job: ${SLURM_JOB_ID:-none}  Commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)  Model: $MODEL"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if [ ${#COMMAND[@]} -gt 0 ]; then
    echo "Command: ${COMMAND[*]}"
    "${COMMAND[@]}"
    exit
fi
python -m pytest -q -p no:cacheprovider -m gpu tests/test_backends.py
houseedge-audit smoke --model "$MODEL" --n 4
