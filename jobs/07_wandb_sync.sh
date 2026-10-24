#!/bin/bash
# Step 07: upload the offline W&B runs to wandb.ai. Plain bash on a LOGIN node, not sbatch:
#   bash jobs/07_wandb_sync.sh                # sync every run that is not synced yet
#   bash jobs/07_wandb_sync.sh --dry-run      # list the runs and what would happen; sends nothing
#   bash jobs/07_wandb_sync.sh outputs/wandb/wandb/offline-run-20261024_042123-ihlpc0cr
# Options:
#   --dry-run      list each run as synced, active or to sync; needs no API key
#   --retries N    attempts per run (default 3)
#   --min-age MIN  skip runs whose .wandb file changed in the last MIN minutes (default 15):
#                  their job may still be logging
#   RUN_DIR ...    only these run directories (default: every offline run)
#
# Every job logs offline into outputs/wandb/wandb/offline-run-<date>_<time>-<id>/
# (houseedge.wandb_utils). For each run directory, oldest first, the script runs
# `wandb sync --mark-synced <dir>` and prints the run URL. wandb itself retries failed
# requests; a sync that still fails is run again, up to --retries attempts in all, with no
# wait in between. wandb marks a synced run with run-<id>.wandb.synced next to its .wandb
# file, and marked runs are skipped, so a rerun uploads only new runs. wandb marks only runs
# that finished: a run without an exit record (a killed job) is uploaded but not marked, and
# is uploaded again by the next sync.
#
# Needs WANDB_API_KEY (WANDB_ENTITY optional; default: the key's default entity) in
# $HOME/.houseedge_secrets, which scripts/cluster_env.sh sources (template:
# docs/houseedge_secrets.example). Exit status: 0 when no sync failed, 1 when some did,
# 2 on a usage error.
#
# Scheduling: if the cluster allows it, scrontab (Slurm's cron) can run the sync. The
# Alliance docs do not describe scrontab for Nibi (and say crontab is not offered on Fir,
# Narval and Rorqual), so ask technical support first. A scrontab entry is edited on the
# login node (`scrontab -e`) but each run is a small Slurm job on a compute node, which can
# upload because Nibi's compute nodes have internet access (docs: Nibi). Daily at 03:00:
#   #SCRON --account=def-yassine --time=00:30:00 --cpus-per-task=1 --mem=1G
#   #SCRON --output=/scratch/omidreza/houseedge/outputs/logs/wandb_sync_%j.out
#   0 3 * * * bash /scratch/omidreza/houseedge/jobs/07_wandb_sync.sh

set -euo pipefail
cd /scratch/omidreza/houseedge

usage() { sed -n '2,/^$/{s/^# \{0,1\}//;p}' "$0"; }

DRY_RUN=false
RETRIES=3
MIN_AGE=15
RUN_DIRS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN=true ;;
        --retries) RETRIES="${2:-}"; shift ;;
        --min-age) MIN_AGE="${2:-}"; shift ;;
        -h|--help) usage; exit 0 ;;
        -*) echo "unknown option $1 (see --help)" >&2; exit 2 ;;
        *) RUN_DIRS+=("${1%/}") ;;
    esac
    shift
done
[[ "$RETRIES" =~ ^[1-9][0-9]*$ ]] || { echo "--retries needs a positive whole number" >&2; exit 2; }
[[ "$MIN_AGE" =~ ^[0-9]+$ ]] || { echo "--min-age needs a whole number of minutes" >&2; exit 2; }

source scripts/cluster_env.sh
source "$HOUSEEDGE_ENV/bin/activate"

if ! $DRY_RUN && [ -z "${WANDB_API_KEY:-}" ]; then
    echo "WANDB_API_KEY is not set. Add 'export WANDB_API_KEY=\"...\"' to \$HOME/.houseedge_secrets" \
         "(template: docs/houseedge_secrets.example; chmod 600), or use --dry-run." >&2
    exit 1
fi

RUNS_ROOT="$WANDB_DIR/wandb"
if [ ${#RUN_DIRS[@]} -eq 0 ]; then
    shopt -s nullglob
    RUN_DIRS=("$RUNS_ROOT"/offline-run-*)
    shopt -u nullglob
fi
echo "W&B run directories: ${#RUN_DIRS[@]}$($DRY_RUN && echo ' (dry run: nothing is sent)' || true)"

n_synced=0 n_active=0 n_todo=0 n_done=0 n_failed=0 n_bad=0
URLS=()
FAILED=()
for dir in "${RUN_DIRS[@]}"; do
    name="${dir#"$PROJECT_ROOT"/}"
    shopt -s nullglob
    files=("$dir"/run-*.wandb)
    shopt -u nullglob
    if [ ! -d "$dir" ] || [ ${#files[@]} -ne 1 ]; then
        echo "skip     $name: not a run directory with one run-*.wandb file"
        n_bad=$((n_bad + 1))
        continue
    fi
    wandb_file="${files[0]}"
    run_id="${wandb_file##*/run-}"
    run_id="${run_id%.wandb}"
    if [ -e "$wandb_file.synced" ]; then
        echo "synced   $name"
        n_synced=$((n_synced + 1))
        continue
    fi
    if [ "$MIN_AGE" -gt 0 ] && [ -n "$(find "$wandb_file" -mmin "-$MIN_AGE" -print)" ]; then
        echo "active   $name: written in the last $MIN_AGE min (its job may still be logging); skipped"
        n_active=$((n_active + 1))
        continue
    fi
    n_todo=$((n_todo + 1))
    if $DRY_RUN; then
        echo "to sync  $name (run $run_id, $(du -sh "$dir" | cut -f1), last written $(date -r "$wandb_file" '+%F %R'))"
        continue
    fi

    ok=false
    for attempt in $(seq 1 "$RETRIES"); do
        echo "syncing  $name (attempt $attempt of $RETRIES)"
        # WANDB_MODE=offline from cluster_env.sh is for the jobs; stdin from /dev/null so that a
        # rejected key fails instead of waiting at a login prompt
        status=0
        out=$(WANDB_MODE=online wandb sync --mark-synced "$dir" < /dev/null 2>&1) || status=$?
        if [ -n "$out" ]; then
            printf '%s\n' "$out" | sed 's/^/    /'
        fi
        url=$(grep -o -m 1 'Syncing: [^ ]*' <<< "$out" | cut -d' ' -f2 || true)
        if [ "$status" -eq 0 ] && [ -n "$url" ] && grep -q 'done\.' <<< "$out"; then
            ok=true
            break
        fi
        echo "    failed: exit status $status, ${url:+url $url but }no 'Syncing: <url> ... done.' line"
    done
    if $ok; then
        n_done=$((n_done + 1))
        if [ -e "$wandb_file.synced" ]; then
            URLS+=("$url  $name")
        else
            URLS+=("$url  $name (no exit record: uploaded, not marked; the next sync uploads it again)")
        fi
    else
        n_failed=$((n_failed + 1))
        FAILED+=("$name")
    fi
done

echo ""
if $DRY_RUN; then
    echo "Dry run: $n_todo to sync, $n_synced already synced, $n_active active, $n_bad not run directories."
    [ -n "${WANDB_API_KEY:-}" ] || echo "WANDB_API_KEY is not set: the sync itself needs it in \$HOME/.houseedge_secrets."
    exit 0
fi
echo "Synced $n_done of $n_todo; $n_synced already synced, $n_active active, $n_bad not run directories, $n_failed failed."
if [ ${#URLS[@]} -gt 0 ]; then
    echo "Run URLs:"
    printf '  %s\n' "${URLS[@]}"
fi
if [ "$n_failed" -gt 0 ]; then
    echo "Failed after $RETRIES attempts (rerun the script to retry):" >&2
    printf '  %s\n' "${FAILED[@]}" >&2
    exit 1
fi
