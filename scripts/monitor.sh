#!/bin/bash
# Job and output status of HouseEdge, printed once (CLAUDE.md: query Slurm at most once a
# minute, so do not run this in a tight loop):
#   1. squeue: the he_* jobs of $USER, one line per job, and array tasks per job name and state;
#   2. houseedge-audit status of every audit experiment that has a config (EXPS), summed
#      over seeds, and its task summaries (SPEC §8.6) by status, listing the unfinished ones;
#   3. sacct: GPU-hours of the he_* jobs since MONITOR_SINCE, per job name and GPU type
#      (elapsed x GPUs), and H100-equivalent hours (billing / 12200 per hour: a full H100
#      bills 12200, a 3g.40gb MIG slice 5228);
#   4. the last lines of the newest non-empty error logs (outputs/slurm_logs/he_*.err and the
#      executor logs outputs/logs/<exp>/*.err).
# Usage, from the project root on a login node:
#   bash scripts/monitor.sh [-n N_LOGS] [-l LINES]
#   MONITOR_SINCE=2026-10-01 bash scripts/monitor.sh

set -o pipefail
cd /scratch/omidreza/houseedge

N_LOGS=3
LINES=5
while [[ $# -gt 0 ]]; do
    case $1 in
        -n) N_LOGS="$2"; shift 2 ;;
        -l) LINES="$2"; shift 2 ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "Error: unknown argument $1" >&2; exit 2 ;;
    esac
done
SINCE="${MONITOR_SINCE:-2026-10-01}"
EXPS="pilot audit_core audit_mitigation audit_api"

echo "== squeue (he_* jobs of $USER, $(date '+%F %T'))"
squeue -u "$USER" -h -o "%i|%j|%T|%M|%l|%b|%R" | awk -F'|' '$2 ~ /^he_/' \
    | column -t -s'|' -N JOBID,NAME,STATE,TIME,LIMIT,GRES,REASON
squeue -u "$USER" -r -h -o "%j %T" | awk '$1 ~ /^he_/ {n[$1" "$2]++} END {for (k in n) print "  " k ": " n[k] " tasks"}' \
    | sort

source scripts/cluster_env.sh >/dev/null 2>&1
source "$HOUSEEDGE_ENV/bin/activate"
for exp in $EXPS; do
    [ -f "configs/$exp.json" ] || continue
    echo ""
    echo "== houseedge-audit status --exp $exp (summed over seeds)"
    # task lines "arm  model  sN  done/expected complete  n error  state  path" summed per
    # arm x model; other lines (errors) are printed as they are, missing ids left out
    houseedge-audit status --exp "$exp" --max-ids 1 2>&1 | grep -v '^    ' | awk '
        $1 == "total:" { total = $0; next }
        NF >= 8 && $4 ~ /^[0-9]+\/[0-9]+$/ {
            key = $1 "  " $2
            if (!(key in tasks)) keys[++n] = key
            split($4, de, "/"); done[key] += de[1]; expected[key] += de[2]; err[key] += $6
            state[key, $8]++; tasks[key]++
            next
        }
        { print }
        END {
            for (i = 1; i <= n; i++) {
                k = keys[i]
                printf "  %-30s %6d/%-6d complete %4d error   tasks: %d final, %d partial, %d not started\n",
                    k, done[k], expected[k], err[k], state[k, "final"], state[k, "partial"], state[k, "none"]
            }
            if (total != "") print "  " total
        }'
    # task summaries (SPEC §8.6), written when a task ends: count by status, and the others
    summaries=(outputs/"$exp"/"$exp"__*.json)
    if [ -f "${summaries[0]}" ]; then
        jq -r -s '"  summaries: " + (group_by(.status) | map("\(length) \(.[0].status)") | join(", ")),
            (.[] | select(.status != "complete")
             | "    \(.status) \(.arm) \(.model_slug) s\(.seed): \(.n_complete)/\(.n_expected) complete, \(.n_error) error \((.error // "")[0:150])")' \
            "${summaries[@]}"
    fi
done

echo ""
echo "== GPU-hours of he_* jobs since $SINCE (sacct)"
sacct -u "$USER" -X -n -P -S "$SINCE" --format=JobName,ElapsedRaw,AllocTRES | awk -F'|' '
    $1 ~ /^he_/ {
        gpus = 0; type = ""; billing = 0
        n = split($3, tres, ",")
        for (i = 1; i <= n; i++) {
            split(tres[i], kv, "=")
            if (kv[1] ~ /^gres\/gpu:/) { type = substr(kv[1], 10); gpus = kv[2] }
            if (kv[1] == "billing") billing = kv[2]
        }
        if (gpus == 0) next
        key = $1 " " type
        hours[key] += $2 * gpus / 3600; h100[key] += $2 * billing / 12200 / 3600; jobs[key]++
    }
    END {
        for (k in hours) {
            printf "  %-40s %4d tasks  %8.2f GPU-h  %8.2f H100-eq h\n", k, jobs[k], hours[k], h100[k]
            total += h100[k]
        }
        printf "  total: %.2f H100-equivalent hours\n", total
    }' | sort

echo ""
echo "== newest error logs (last $LINES lines)"
ls -t outputs/slurm_logs/he_*.err outputs/logs/*/*.err 2>/dev/null | while read -r f; do
    [ -s "$f" ] && echo "$f"
done | head -n "$N_LOGS" | while read -r f; do
    echo "--- $f ($(date -r "$f" '+%F %T'))"
    tail -n "$LINES" "$f"
done
exit 0  # head ends the log listing early (SIGPIPE); the report itself is complete
