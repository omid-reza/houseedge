#!/bin/bash
#SBATCH --account=def-yassine
#SBATCH --job-name=he_01_env
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --output=outputs/slurm_logs/%x_%j.out
#SBATCH --error=outputs/slurm_logs/%x_%j.err

# Step 01: create (or update) the HouseEdge virtualenv $HOUSEEDGE_ENV, install
# requirements.txt from the Alliance wheelhouse and the houseedge package (editable).
# Submit from the project root, since the log paths above are relative to it:
#   mkdir -p outputs/slurm_logs && sbatch jobs/01_setup_env.sbatch [--recreate] [--locked]
#
# Idempotent: re-running installs only missing or changed packages and never deletes the
# env; --recreate removes it first. Packages missing from the wheelhouse fall back to PyPI,
# which needs internet. Without it (compute node), run this file on a login node instead:
#   bash jobs/01_setup_env.sbatch
#
# --locked installs the exact versions of requirements.lock.txt (as pip constraints) instead
# of the newest ones in the wheelhouse, e.g. to rebuild on another cluster the env that wrote
# the existing transcripts; the lock file is then rewritten unchanged.
#
# Writes requirements.lock.txt (pip freeze) and outputs/env_report.txt.

set -euo pipefail
cd /scratch/omidreza/houseedge
source scripts/cluster_env.sh

RECREATE=0
CONSTRAINTS=()
for arg in "$@"; do
    case "$arg" in
        --recreate) RECREATE=1 ;;
        --locked) CONSTRAINTS=(-c requirements.lock.txt) ;;
        *) echo "Unknown argument: $arg (usage: 01_setup_env.sbatch [--recreate] [--locked])" >&2; exit 2 ;;
    esac
done
if [ ${#CONSTRAINTS[@]} -gt 0 ] && [ ! -f requirements.lock.txt ]; then
    echo "--locked: requirements.lock.txt not found" >&2
    exit 1
fi

ENV_DIR="${HOUSEEDGE_ENV:-/scratch/omidreza/houseedge_env}"
echo "Host: $(hostname)  Slurm job: ${SLURM_JOB_ID:-none}  Env: $ENV_DIR"

if [ "$RECREATE" -eq 1 ] && [ -d "$ENV_DIR" ]; then
    echo "--recreate: removing $ENV_DIR"
    rm -rf -- "$ENV_DIR"
fi

# The -p interpreter is the module python loaded by scripts/cluster_env.sh
if [ ! -x "$ENV_DIR/bin/python" ]; then
    virtualenv --no-download -p "$(command -v python)" "$ENV_DIR"
fi
source "$ENV_DIR/bin/activate"

pip install --no-index --upgrade "${CONSTRAINTS[@]}" pip setuptools wheel

# Requirements: the whole file from the wheelhouse; on failure, package by package from
# the wheelhouse, then from PyPI for whatever is still missing (all under --locked's
# constraints)
pypi_reachable() {
    python -c "import urllib.request; urllib.request.urlopen('https://pypi.org/simple/pip/', timeout=15)" \
        >/dev/null 2>&1
}

if ! pip install --no-index "${CONSTRAINTS[@]}" -r requirements.txt; then
    echo "Wheelhouse install of requirements.txt failed; retrying package by package"
    mapfile -t REQS < <(sed -e 's/#.*//' -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' requirements.txt | grep -v '^$')
    MISSING=()
    for req in "${REQS[@]}"; do
        pip install --no-index "${CONSTRAINTS[@]}" "$req" || MISSING+=("$req")
    done
    if [ "${#MISSING[@]}" -gt 0 ]; then
        echo "Not installable from the Alliance wheelhouse: ${MISSING[*]}"
        if ! pypi_reachable; then
            echo "PyPI is unreachable (no internet on this node). Missing packages:" >&2
            printf '  %s\n' "${MISSING[@]}" >&2
            echo "run: bash jobs/01_setup_env.sbatch on a login node" >&2
            exit 1
        fi
        FAILED=()
        for req in "${MISSING[@]}"; do
            pip install "${CONSTRAINTS[@]}" "$req" || FAILED+=("$req")
        done
        if [ "${#FAILED[@]}" -gt 0 ]; then
            echo "Could not install from the wheelhouse or PyPI:" >&2
            printf '  %s\n' "${FAILED[@]}" >&2
            exit 1
        fi
    fi
fi

# The houseedge package; its dependencies (requirements.txt) are installed by now
pip install --no-index "${CONSTRAINTS[@]}" -e .

python -c "import torch, transformers, wandb, statsmodels, openai, anthropic, pyarrow; print(torch.__version__, torch.cuda.is_available())"

# Lock file: exact versions in the env (the editable houseedge itself is left out), in
# pip freeze format; `pip list --format=freeze` writes name==version even for pyarrow,
# which `pip freeze` lists as a file:// URL of the arrow module build
{
    echo "# Written by jobs/01_setup_env.sbatch (pip freeze of \$HOUSEEDGE_ENV); do not edit."
    echo "# pyarrow comes from the arrow module loaded by scripts/cluster_env.sh."
    pip list --format=freeze --exclude-editable
} > requirements.lock.txt.tmp
mv requirements.lock.txt.tmp requirements.lock.txt

mkdir -p outputs
{
    echo "date: $(date -Iseconds)"
    echo "host: $(hostname)"
    echo "slurm_job_id: ${SLURM_JOB_ID:-none}"
    echo "venv: $ENV_DIR"
    echo "python: $(command -v python)"
    python - <<'EOF'
import platform
import sys
from importlib.metadata import version

import torch

print("python_version:", platform.python_version())
print("base_python:", sys.base_prefix)
print("torch:", torch.__version__)
print("torch_cuda_build:", torch.version.cuda)
print("cuda_available:", torch.cuda.is_available())
for pkg in ["houseedge", "transformers", "accelerate", "openai", "anthropic", "wandb",
            "numpy", "pandas", "pyarrow", "scipy", "statsmodels", "click", "pytest"]:
    print(f"{pkg}: {version(pkg)}")
EOF
    echo "modules:"
    module -t list 2>&1 | sed 's/^/  /'
} > outputs/env_report.txt.tmp
mv outputs/env_report.txt.tmp outputs/env_report.txt

echo "Environment ready: $ENV_DIR"
cat outputs/env_report.txt
