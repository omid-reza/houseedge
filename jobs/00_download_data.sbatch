#!/bin/bash
#SBATCH --account=def-yassine
#SBATCH --job-name=he_00_download
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=outputs/slurm_logs/%x_%j.out
#SBATCH --error=outputs/slurm_logs/%x_%j.err

# Step 00: download the raw data sources (configs/data_sources.json) into data/original/.
# Submit from the project root, since the log paths above are relative to it:
#   sbatch jobs/00_download_data.sbatch [--only ID] [--dry-run] [--force]
#
# Internet access from compute nodes depends on the cluster:
#   - Narval, Béluga, Graham: compute nodes have no internet. There, run this file
#     directly on a login node (or the data-transfer node):
#       bash jobs/00_download_data.sbatch
#   - Cedar: sbatch works.
#   - Nibi (Graham's successor): the Alliance docs say all Nibi nodes have internet
#     access, so sbatch works; Nibi has no separate data-transfer node (its login
#     nodes serve that role).

set -euo pipefail
cd /scratch/omidreza/houseedge
module load git-lfs 2>/dev/null || true
bash scripts/download_data.sh "$@"
