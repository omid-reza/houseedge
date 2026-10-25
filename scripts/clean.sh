#!/bin/bash
# Remove regenerable clutter from outputs/. Usage, on a login node:
#   bash scripts/clean.sh [--api-cache] [--dry-run] [--force]
# Always removes:
#   logs        outputs/slurm_logs/*.out and *.err, the executor logs outputs/logs/<exp>/ and
#               the other files in outputs/logs/ (the .placeholder files stay);
#   W&B runs    outputs/wandb/wandb/offline-run-*/ that jobs/07_wandb_sync.sh has synced, i.e.
#               whose run-<id>.wandb has a run-<id>.wandb.synced marker; runs not synced yet
#               (including those still being written) stay.
# Options:
#   --api-cache also removes the API response cache outputs/cache/api_cache.sqlite (and its
#               -wal and -shm files), so the next API run sends its requests again; the cost
#               ledger outputs/cache/api_ledger.jsonl stays
#   --dry-run   print what would be removed; remove nothing
#   --force     clean even while he_* jobs are queued (their logs are still being written,
#               so by default the script refuses)
# Transcripts, judge files, scores, tables, data, model weights and tracked files are never
# touched.

set -euo pipefail
cd /scratch/omidreza/houseedge

API_CACHE=false
DRY_RUN=false
FORCE=false
while [[ $# -gt 0 ]]; do
    case $1 in
        --api-cache) API_CACHE=true ;;
        -d|--dry-run) DRY_RUN=true ;;
        --force) FORCE=true ;;
        -h|--help) sed -n '2,/^$/{s/^# \{0,1\}//;p}' "$0"; exit 0 ;;
        *) echo "Error: unknown argument $1 (try --help)" >&2; exit 2 ;;
    esac
    shift
done

if ! $FORCE && command -v squeue > /dev/null 2>&1; then
    queued=$(squeue -u "$USER" -h -o "%j %i" | awk '$1 ~ /^he_/ {print $2}' | paste -sd, -)
    if [ -n "$queued" ]; then
        echo "Error: HouseEdge jobs are queued or running ($queued) and may still write their logs." \
             "Wait for them to end, or pass --force." >&2
        exit 1
    fi
fi

# remove LABEL PATH...: remove the paths (or list them with --dry-run) and print a count
remove() {
    local label=$1
    shift
    if [ $# -eq 0 ]; then
        echo "$label: nothing to remove"
        return
    fi
    local size
    size=$(du -sch -- "$@" 2>/dev/null | tail -n 1 | cut -f1)
    if $DRY_RUN; then
        echo "$label: would remove $# paths ($size)"
        printf '  %s\n' "$@"
    else
        rm -rf -- "$@"
        echo "$label: removed $# paths ($size)"
    fi
}

shopt -s nullglob

remove "Slurm logs" outputs/slurm_logs/*.out outputs/slurm_logs/*.err
remove "executor logs" outputs/logs/*  # the glob skips the .placeholder file

synced=()
for dir in outputs/wandb/wandb/offline-run-*/; do
    markers=("$dir"run-*.wandb.synced)
    if [ ${#markers[@]} -gt 0 ]; then
        synced+=("${dir%/}")
    fi
done
remove "synced W&B runs" "${synced[@]}"
latest=outputs/wandb/wandb/latest-run
if ! $DRY_RUN && [ -L "$latest" ] && [ ! -e "$latest" ]; then
    rm -f -- "$latest"  # pointed at a removed run; wandb recreates it
fi

if $API_CACHE; then
    cache=()
    for path in outputs/cache/api_cache.sqlite{,-wal,-shm}; do
        if [ -e "$path" ]; then
            cache+=("$path")
        fi
    done
    remove "API cache" "${cache[@]}"
fi
