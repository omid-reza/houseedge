#!/bin/bash
# Resubmit the failed array tasks of a grid experiment's last submission (CLAUDE.md, SPEC §8.6).
# Usage, from the project root on a login node:
#   bash scripts/retry_failed.sh EXP [--time-multiplier X] [--job ID[,ID...]] [--since DATE] [--dry-run]
#
# 1. sacct (one query): the array jobs named slurm.job_name of configs/EXP.json since DATE
#    (default: 30 days ago). The last submission is the newest of them plus those submitted
#    up to 2 minutes before it, since submit_slurm.sh submits one array job per resource
#    group; --job names the array jobs of a submission instead.
# 2. The array indices of that submission that ended FAILED, TIMEOUT, OUT_OF_MEMORY or
#    CANCELLED. A task with conversations in error exits non-zero, so FAILED covers incomplete
#    tasks too. An index whose task summary outputs/EXP/EXP__<params>.json (SPEC §8.6) says
#    "complete" with finished_at after the failed attempt ended is skipped (done since).
# 3. One scripts/submit_slurm.sh call per task group (houseedge.slurm: the config's slurm block
#    and slurm.by_model) with -- --array=<failed indices>[%max_concurrent] --time=<time x X>:
#    the same config, the same resources, X times the time limit (default X = 1). The tasks
#    resume: complete records are skipped, records in error are redone.
# 4. Appends the new job ids to outputs/JOBS.md.
#
# Jobs that depend on the failed array with afterok (scripts/pipeline.sh) never start: they
# stay pending with reason DependencyNeverSatisfied. Cancel them and re-arm the pipeline with
# --after <the new job ids>.
#   bash scripts/retry_failed.sh audit_core --time-multiplier 1.5
#   bash scripts/retry_failed.sh pilot --dry-run
# --sacct-file FILE reads `sacct -X -n -P --format=JobID,JobName,State,Submit,End` output from
# FILE instead of calling sacct (testing).

set -euo pipefail
cd /scratch/omidreza/houseedge

show_help() { awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; }

EXP=""
MULTIPLIER=1
JOBS=""
SINCE=$(date -d '30 days ago' +%F)
DRY_RUN=false
SACCT_FILE=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --time-multiplier) MULTIPLIER="$2"; shift 2 ;;
        --time-multiplier=*) MULTIPLIER="${1#*=}"; shift ;;
        --job) JOBS="$2"; shift 2 ;;
        --job=*) JOBS="${1#*=}"; shift ;;
        --since) SINCE="$2"; shift 2 ;;
        --since=*) SINCE="${1#*=}"; shift ;;
        --sacct-file) SACCT_FILE="$2"; shift 2 ;;
        -d|--dry-run) DRY_RUN=true; shift ;;
        -h|--help) show_help; exit 0 ;;
        -*) echo "Error: unknown option $1" >&2; exit 2 ;;
        *)
            [ -z "$EXP" ] || { echo "Error: unexpected argument $1" >&2; exit 2; }
            EXP="$1"; shift ;;
    esac
done
[ -n "$EXP" ] || { echo "Error: EXP is required (try --help)" >&2; exit 2; }
CONFIG_FILE="configs/$EXP.json"
[ -f "$CONFIG_FILE" ] || { echo "Error: config file not found: $CONFIG_FILE" >&2; exit 1; }
[[ "$MULTIPLIER" =~ ^[0-9]*\.?[0-9]+$ ]] || { echo "Error: --time-multiplier must be a positive number" >&2; exit 2; }
[[ -z "$JOBS" || "$JOBS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "Error: --job takes array job ids, e.g. 123,124" >&2; exit 2; }
JOB_NAME=$(jq -r '.slurm.job_name // "experiment"' "$CONFIG_FILE")

# Virtualenv as in submit_slurm.sh: $HOUSEEDGE_ENV, or ./env only if the former is missing
HOUSEEDGE_ENV="${HOUSEEDGE_ENV:-/scratch/omidreza/houseedge_env}"
if [ ! -d "$HOUSEEDGE_ENV" ] && [ -d env ]; then
    HOUSEEDGE_ENV=env
fi
source "$HOUSEEDGE_ENV/bin/activate"

TMP_FILES=()
trap 'rm -f "${TMP_FILES[@]}"' EXIT
if [ -z "$SACCT_FILE" ]; then
    SACCT_FILE=$(mktemp)
    TMP_FILES+=("$SACCT_FILE")
    if [ -n "$JOBS" ]; then
        sacct -X -n -P -j "$JOBS" --format=JobID,JobName,State,Submit,End > "$SACCT_FILE"
    else
        sacct -u "$USER" -X -n -P -S "$SINCE" --name="$JOB_NAME" --format=JobID,JobName,State,Submit,End \
            > "$SACCT_FILE"
    fi
fi

# Select the failed tasks: a report on stderr, then one line per task group on stdout,
# "<array spec>|<time>|<models, comma-separated>|<array job ids of the failed attempts>"
PLAN=$(python - "$CONFIG_FILE" "$EXP" "$JOB_NAME" "$SACCT_FILE" "$MULTIPLIER" "$JOBS" <<'PY'
import json
import math
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

from houseedge import slurm

config_path, exp, job_name, sacct_path, multiplier, jobs = sys.argv[1:7]
RETRY = ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED")
WINDOW = timedelta(minutes=2)


def report(msg: str) -> None:
    print(msg, file=sys.stderr)


def expand(spec: str) -> list[int]:
    """Array indices of a sacct range "0-9,30-39%10"."""
    out: list[int] = []
    for part in spec.split("%")[0].split(","):
        lo, _, hi = part.partition("-")
        out.extend(range(int(lo), int(hi or lo) + 1))
    return out


def seconds(t: str) -> int:
    """Slurm time limit (M, M:S, H:M:S, D-H, D-H:M, D-H:M:S) in seconds."""
    days, _, rest = t.rpartition("-") if "-" in t else ("0", "", t)
    parts = [int(p) for p in rest.split(":")]
    if "-" in t:
        h, m, s = (parts + [0, 0])[:3]
    else:
        h, m, s = {1: [0, parts[0], 0], 2: [0, *parts], 3: parts}[len(parts)]
    return ((int(days) * 24 + h) * 60 + m) * 60 + s


def slurm_time(total: int) -> str:
    minutes = math.ceil(total / 60)
    d, rest = divmod(minutes, 24 * 60)
    return f"{d}-{rest // 60:02d}:{rest % 60:02d}:00"


config = json.loads(Path(config_path).read_text())
combos = slurm.combinations(config)
out_dir = Path(config.get("executor", {}).get("output_dir", "outputs")) / exp

# array job id -> {"submit", "tasks": {index: (state, end)}}
arrays: dict[int, dict] = {}
for line in Path(sacct_path).read_text().splitlines():
    fields = line.split("|")
    if len(fields) < 5 or fields[1] != job_name:
        continue
    m = re.fullmatch(r"(\d+)_(\d+|\[[^\]]+\])", fields[0])
    if not m:
        continue  # not an array task
    job = arrays.setdefault(int(m.group(1)), {"submit": datetime.fromisoformat(fields[3]), "tasks": {}})
    state = fields[2].split()[0]
    end = None if fields[4] in ("", "Unknown", "None") else datetime.fromisoformat(fields[4])
    for index in expand(m.group(2).strip("[]")):
        job["tasks"][index] = (state, end)
if not arrays:
    report(f"no array job named {job_name} " + (f"among {jobs}" if jobs else "in sacct (try --since or --job)"))
    sys.exit(0)

if jobs:
    selected = sorted(arrays)
else:
    newest = max(a["submit"] for a in arrays.values())
    selected = sorted(j for j, a in arrays.items() if a["submit"] >= newest - WINDOW)
report(f"{exp}: submission {', '.join(map(str, selected))} ({job_name}, "
       f"submitted {min(arrays[j]['submit'] for j in selected):%Y-%m-%d %H:%M})")

failed: dict[int, tuple[int, str]] = {}  # index -> (array job id, state)
states: dict[str, int] = {}
for j in selected:
    for index, (state, end) in sorted(arrays[j]["tasks"].items()):
        states[state] = states.get(state, 0) + 1
        if state not in RETRY:
            continue
        if index >= len(combos):
            report(f"  {j}_{index}: {state}, but {config_path} has only {len(combos)} tasks; not retried")
            continue
        params = combos[index]
        name = f"{exp}__" + "__".join(f"{k}={v}".replace("/", "_") for k, v in params.items()) + ".json"
        summary_path = out_dir / name
        summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
        detail = ("no task summary" if not summary else
                  f"summary {summary.get('status')}: {summary.get('n_complete')}/{summary.get('n_expected')} "
                  f"complete, {summary.get('n_error')} error")
        finished = summary.get("finished_at")
        if (summary.get("status") == "complete" and finished and end is not None
                and datetime.fromisoformat(finished).astimezone().replace(tzinfo=None) > end):
            report(f"  {j}_{index}: {state}, {detail} since ({finished}); not retried")
            continue
        report(f"  {j}_{index}: {state}  {' '.join(f'{k}={v}' for k, v in params.items())}  ({detail})")
        failed[index] = (j, state)
report("  tasks by state: " + ", ".join(f"{n} {s}" for s, n in sorted(states.items())))
if any(s in ("PENDING", "RUNNING", "REQUEUED", "SUSPENDED", "CONFIGURING", "COMPLETING") for s in states):
    report("  warning: tasks of this submission have not ended; a retry becomes the last submission, so "
           f"check the others later with --job {','.join(map(str, selected))}")
if not failed:
    report("nothing to retry")
    sys.exit(0)

factor = float(multiplier)
for group in slurm.task_groups(config):
    indices = [i for i in group.indices if i in failed]
    if indices:
        time = group.resources["time"]
        if factor != 1:
            time = slurm_time(math.ceil(seconds(str(time)) * factor))
        attempts = sorted({str(failed[i][0]) for i in indices})
        print("|".join([slurm.array_spec(indices), str(time), ",".join(group.models), ",".join(attempts)]))
PY
)

[ -n "$PLAN" ] || exit 0
MAX_CONCURRENT=$(jq -r '.slurm.max_concurrent // empty' "$CONFIG_FILE")
SUBMIT_LOG=$(mktemp)
TMP_FILES+=("$SUBMIT_LOG")
NEW_ROWS=()
while IFS='|' read -r SPEC TIME MODELS ATTEMPTS; do
    ARGS=(-n "$EXP")
    if [ -n "$MODELS" ]; then ARGS+=(-m "$MODELS"); fi
    if $DRY_RUN; then ARGS+=(--dry-run); fi
    ARGS+=(-- "--array=$SPEC${MAX_CONCURRENT:+%$MAX_CONCURRENT}" "--time=$TIME")
    echo "Retrying indices $SPEC${MODELS:+ (models: $MODELS)} of $ATTEMPTS, time limit $TIME"
    bash scripts/submit_slurm.sh "${ARGS[@]}" | tee "$SUBMIT_LOG"
    NEW_ID=$(sed -n 's/^Submitted batch job \([0-9]*\).*/\1/p' "$SUBMIT_LOG" | paste -sd, -)
    if [ -n "$NEW_ID" ]; then
        NEW_ROWS+=("| $NEW_ID | \`$EXP\` | ${MODELS:-all} | $SPEC | $ATTEMPTS | $TIME |")
    fi
done <<< "$PLAN"

if ! $DRY_RUN && [ ${#NEW_ROWS[@]} -gt 0 ]; then
    {
        echo ""
        echo "## $(date '+%F %H:%M %Z'): retry_failed $EXP"
        echo ""
        echo "**Code:** commit \`$(git rev-parse --short HEAD)\`. \`bash scripts/retry_failed.sh $EXP --time-multiplier $MULTIPLIER\`"
        echo ""
        echo "| Job id | Exp | Models | Array indices | Retry of | Time limit |"
        echo "|---|---|---|---|---|---|"
        printf '%s\n' "${NEW_ROWS[@]}"
    } >> outputs/JOBS.md
    echo "Appended the new job ids to outputs/JOBS.md"
    STUCK=$(squeue -u "$USER" -h -t PD -o "%i %j %r" | awk '$3 == "DependencyNeverSatisfied" {print "  " $1 " " $2}')
    if [ -n "$STUCK" ]; then
        echo "Jobs that will never start (an afterok dependency failed); scancel them, then re-arm"
        echo "scripts/pipeline.sh with --after <the new job ids>:"
        echo "$STUCK"
    fi
fi
