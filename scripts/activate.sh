#!/bin/bash
# Interactive helper: load the cluster environment and activate the HouseEdge venv.
# Source it (do not execute it):
#   source scripts/activate.sh
# The venv is created by jobs/01_setup_env.sbatch.

source "$(dirname "${BASH_SOURCE[0]}")/cluster_env.sh"
if [ -f "$HOUSEEDGE_ENV/bin/activate" ]; then
    source "$HOUSEEDGE_ENV/bin/activate"
else
    echo "No venv at $HOUSEEDGE_ENV; create it with: sbatch jobs/01_setup_env.sbatch" >&2
    return 1 2>/dev/null || exit 1
fi
