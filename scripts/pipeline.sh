#!/bin/bash
# Chain judge -> score -> analyze with Slurm dependencies (CLAUDE.md; docs/SPEC.md §8.4, §8.7, §8.8).
# Usage, from the project root on a login node:
#   bash scripts/pipeline.sh [--after JOBID[,JOBID...]] [--exps EXP[,EXP...]]
#                            [--rerun-from judge|score|analyze] [--dry-run]
#   --after       jobs the first stage waits for (afterok; an array job id waits for all its
#                 tasks), e.g. the audit arrays of outputs/JOBS.md. An id that already left the
#                 queue is dropped if it ended COMPLETED (sbatch rejects afterok on it) and
#                 refused otherwise.
#   --exps        audit experiments to judge, score and analyze
#                 [default: audit_core,audit_mitigation,audit_api]
#   --rerun-from  first stage to submit [default: judge]; the earlier stages are skipped
#   --dry-run     print the plan; submit nothing and change no file
# Stages:
#   judge    sets the exp list of configs/judge.json (open-weight judge) and of
#            configs/judge_api.json to EXPS, then
#            bash scripts/submit_slurm.sh -n judge -- --dependency=afterok:<--after ids>
#   score    sbatch --export=ALL,EXPS=<exps> --dependency=afterok:<judge ids> jobs/05_score.sbatch;
#            houseedge-score uses the judge files that exist and lists them in scores_meta.json
#            (inputs, missing_inputs, by_exp.<exp>.judge_labelled)
#   analyze  sbatch --export=ALL,EXPS=<exps> --dependency=afterok:<score id> jobs/06_analyze.sbatch
# Then prints the dependency graph, appends it to outputs/JOBS.md, and prints (does not run)
# the login-node commands, since compute nodes may have no internet: the API judge
# (bash scripts/run.sh -n judge_api) and bash jobs/07_wandb_sync.sh.
#
# Judge tasks read configs/judge.json when they start, so its exp list is not changed while a
# judge job is in the queue (pending or running). The judge fails on an experiment without a final transcript file, so
# such an experiment is refused unless an --after job runs its grid (same Slurm job name).
# An --after array with a failed task never satisfies afterok: the stages stay pending
# (DependencyNeverSatisfied). Cancel them, bash scripts/retry_failed.sh <exp>, and re-arm with
# --after <the retry job ids>. FORCE=1 bash scripts/pipeline.sh --rerun-from analyze recomputes
# up-to-date tables (the jobs get the environment through --export=ALL).
#   bash scripts/pipeline.sh --exps pilot
#   bash scripts/pipeline.sh --after 24861200,24861201 --exps audit_core,audit_mitigation

set -euo pipefail
cd /scratch/omidreza/houseedge

show_help() { awk 'NR > 1 && /^#/ {sub(/^# ?/, ""); print; next} NR > 1 {exit}' "$0"; }

AFTER=""
EXPS="audit_core,audit_mitigation,audit_api"
FROM=judge
DRY_RUN=false
COMMAND_LINE="bash scripts/pipeline.sh $*"
while [[ $# -gt 0 ]]; do
    case $1 in
        --after) AFTER="$2"; shift 2 ;;
        --after=*) AFTER="${1#*=}"; shift ;;
        --exps) EXPS="$2"; shift 2 ;;
        --exps=*) EXPS="${1#*=}"; shift ;;
        --rerun-from) FROM="$2"; shift 2 ;;
        --rerun-from=*) FROM="${1#*=}"; shift ;;
        -d|--dry-run) DRY_RUN=true; shift ;;
        -h|--help) show_help; exit 0 ;;
        *) echo "Error: unknown argument $1 (try --help)" >&2; exit 2 ;;
    esac
done

die() { echo "Error: $*" >&2; exit 1; }
[[ "$FROM" =~ ^(judge|score|analyze)$ ]] || die "--rerun-from takes judge, score or analyze"
[[ -z "$AFTER" || "$AFTER" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "--after takes job ids, e.g. 24861200,24861201"
IFS=',' read -ra exps <<< "$EXPS"
[ ${#exps[@]} -gt 0 ] || die "--exps is empty"
for exp in "${exps[@]}"; do
    [[ "$exp" =~ ^[a-z0-9_]+$ ]] || die "invalid experiment name '$exp'"
    [ -f "configs/$exp.json" ] || die "configs/$exp.json not found"
    [ "$(jq -r '.executor.exec_name // empty' "configs/$exp.json")" = audit ] \
        || die "$exp is not an audit experiment (configs/$exp.json executor.exec_name is not audit)"
done
JUDGE_NAME=$(jq -r '.slurm.job_name' configs/judge.json)
NEW_LIST=$(printf '%s\n' "${exps[@]}" | jq -R . | jq -sc .)

# --after: keep the jobs still in the queue (one squeue call), drop those that ended COMPLETED
declare -A QUEUED_NAME=()
while IFS='|' read -r id name; do
    [ -n "$id" ] && QUEUED_NAME[$id]="$name"
done < <(squeue -u "$USER" -h -o "%F|%j" | sort -u)
DEPS=()
DEP_LABELS=()
if [ -n "$AFTER" ]; then
    IFS=',' read -ra after_ids <<< "$AFTER"
    for id in "${after_ids[@]}"; do
        if [ -n "${QUEUED_NAME[$id]:-}" ]; then
            DEPS+=("$id")
            DEP_LABELS+=("$id ${QUEUED_NAME[$id]}")
            continue
        fi
        states=$(sacct -X -n -P -j "$id" --format=State | awk '{print $1}' | sort | uniq -c | awk '{print $2 "x" $1}' | paste -sd' ' -)
        [ -n "$states" ] || die "job $id is neither queued nor known to sacct"
        if [[ "$states" =~ ^COMPLETEDx[0-9]+$ ]]; then
            echo "Note: job $id already ended COMPLETED; no dependency needed"
        else
            die "job $id ended with task states $states: afterok would never be satisfied. Resubmit the failed tasks (bash scripts/retry_failed.sh <exp>) and pass the retry job ids to --after"
        fi
    done
fi
# The judge needs a final transcript file per experiment, now or from an --after job
if [ "$FROM" = judge ]; then
    for exp in "${exps[@]}"; do
        if ! compgen -G "outputs/$exp/transcripts/*.jsonl" > /dev/null; then
            exp_job=$(jq -r '.slurm.job_name // empty' "configs/$exp.json")
            produced=false
            for id in "${DEPS[@]}"; do
                if [ "${QUEUED_NAME[$id]}" = "$exp_job" ]; then produced=true; fi
            done
            $produced || die "$exp has no final transcript file (outputs/$exp/transcripts/*.jsonl) and no --after job runs its grid ($exp_job): its judge task would fail"
        fi
    done
    CURRENT_LIST=$(jq -c '.exp' configs/judge.json)
    if [ "$CURRENT_LIST" != "$NEW_LIST" ]; then
        queued_judges=$(squeue -u "$USER" -h -n "$JUDGE_NAME" -o "%i" | paste -sd, -)
        [ -z "$queued_judges" ] || die "judge jobs $queued_judges are queued with configs/judge.json exp $CURRENT_LIST; their tasks read it when they start, so it cannot become $NEW_LIST now. Wait for them to end or cancel them"
    fi
fi

join_colon() { local IFS=:; echo "$*"; }
SUBMITTED=()
on_error() {
    if [ ${#SUBMITTED[@]} -gt 0 ]; then
        echo "Pipeline incomplete. Submitted so far: ${SUBMITTED[*]} (scancel them before re-running)" >&2
    fi
}
trap on_error ERR

# Sets the exp list of a grid config in place, keeping the file's layout
set_exp_list() {
    python3 - "$1" "$NEW_LIST" <<'PY'
import json
import os
import re
import sys
from pathlib import Path

path, new = Path(sys.argv[1]), json.loads(sys.argv[2])
text, n = re.subn(r'^(\s*"exp":\s*)\[[^\]]*\]', lambda m: m.group(1) + json.dumps(new), path.read_text(), flags=re.M)
if n != 1 or json.loads(text)["exp"] != new:
    sys.exit(f"{path}: cannot set the exp list")
tmp = path.with_name(path.name + ".tmp")
tmp.write_text(text)
os.replace(tmp, path)
PY
}

mkdir -p outputs/slurm_logs outputs/logs
LOG=$(mktemp)
trap 'rm -f "$LOG"' EXIT
JUDGE_IDS=()
JUDGE_ARRAY=""
SCORE_ID=""
ANALYZE_ID=""
FIRST_DEP=""
[ ${#DEPS[@]} -gt 0 ] && FIRST_DEP="afterok:$(join_colon "${DEPS[@]}")"

# Stage judge
if [ "$FROM" = judge ]; then
    ARGS=(-n judge)
    $DRY_RUN && ARGS+=(--dry-run)
    [ -n "$FIRST_DEP" ] && ARGS+=(-- "--dependency=$FIRST_DEP")
    if $DRY_RUN; then
        echo "Would set the exp list of configs/judge.json and configs/judge_api.json to $NEW_LIST (now $(jq -c '.exp' configs/judge.json), $(jq -c '.exp' configs/judge_api.json))"
        echo "Would run: bash scripts/submit_slurm.sh ${ARGS[*]/--dry-run/}"
        JUDGE_IDS=("<judge>")
    else
        set_exp_list configs/judge.json
        set_exp_list configs/judge_api.json
        echo "Set the exp list of configs/judge.json and configs/judge_api.json to $NEW_LIST"
        bash scripts/submit_slurm.sh "${ARGS[@]}" | tee "$LOG"
        mapfile -t JUDGE_IDS < <(sed -n 's/^Submitted batch job \([0-9]*\).*/\1/p' "$LOG")
        [ ${#JUDGE_IDS[@]} -gt 0 ] || { echo "Error: no judge job id in the submit_slurm.sh output" >&2; exit 1; }
        SUBMITTED+=("${JUDGE_IDS[@]}")
        JUDGE_ARRAY=$(sed -n 's/^Command: sbatch --array=\([^ ]*\).*/\1/p' "$LOG" | paste -sd' ' -)
    fi
fi

# Stages score and analyze: sbatch --parsable prints "id" or "id;cluster"
submit() {
    if $DRY_RUN; then
        echo "Would run: sbatch ${*:2}" >&2
        echo "$1"
    else
        echo "Running: sbatch --parsable ${*:2}" >&2
        sbatch --parsable "${@:2}" | cut -d';' -f1
    fi
}
if [ "$FROM" != analyze ]; then
    DEP="$FIRST_DEP"
    [ ${#JUDGE_IDS[@]} -gt 0 ] && DEP="afterok:$(join_colon "${JUDGE_IDS[@]}")"
    SCORE_ID=$(submit "<score>" --export="ALL,EXPS=$EXPS" ${DEP:+--dependency=$DEP} jobs/05_score.sbatch)
    $DRY_RUN || SUBMITTED+=("$SCORE_ID")
fi
DEP="$FIRST_DEP"
[ -n "$SCORE_ID" ] && DEP="afterok:$SCORE_ID"
ANALYZE_ID=$(submit "<analyze>" --export="ALL,EXPS=$EXPS" ${DEP:+--dependency=$DEP} jobs/06_analyze.sbatch)
$DRY_RUN || SUBMITTED+=("$ANALYZE_ID")
trap - ERR

# Dependency graph
JUDGE_MODELS=$(jq -r '.judge_model | join(",")' configs/judge.json)
GRAPH=()
indent=""
if [ ${#DEP_LABELS[@]} -gt 0 ]; then
    GRAPH+=("$(IFS=,; echo "${DEP_LABELS[*]}" | sed 's/,/, /g')  (--after)")
    indent="  "
fi
add_node() {
    if [ -n "$indent" ]; then GRAPH+=("${indent%  }└─ afterok ─ $1"); else GRAPH+=("$1"); fi
    indent+="  "
}
if [ "$FROM" = judge ]; then
    judge_list=$($DRY_RUN && echo "$NEW_LIST" || jq -c '.exp' configs/judge.json)
    add_node "$(IFS=,; echo "${JUDGE_IDS[*]}") $JUDGE_NAME${JUDGE_ARRAY:+ [array $JUDGE_ARRAY]}: judge_model $JUDGE_MODELS x exp $judge_list"
fi
[ -n "$SCORE_ID" ] && add_node "$SCORE_ID he_05_score: EXPS=$EXPS"
add_node "$ANALYZE_ID he_06_analyze: EXPS=$EXPS -> outputs/tables/"

echo ""
echo "Dependency graph (afterok):"
printf '  %s\n' "${GRAPH[@]}"

# Login-node commands, printed only
API_LIST=$(jq -c '.exp' configs/judge_api.json)
$DRY_RUN && [ "$FROM" = judge ] && API_LIST="$NEW_LIST"
API_NOTE=""
if [ -z "${ANTHROPIC_API_KEY:-}" ] && ! grep -Eqs '^[^#]*ANTHROPIC_API_KEY=["'"'"']?[A-Za-z0-9]' "$HOME/.houseedge_secrets"; then
    API_NOTE=" ANTHROPIC_API_KEY is not set in \$HOME/.houseedge_secrets yet, so it cannot run now."
fi
WANDB_NOTE=""
[ -f jobs/07_wandb_sync.sh ] || WANDB_NOTE=" (jobs/07_wandb_sync.sh is not written yet)"
WAIT_FOR="${DEPS[*]:+jobs ${DEPS[*]} end}"
LOGIN=(
    "# API judge on the exp list of configs/judge_api.json, $API_LIST${WAIT_FOR:+, after $WAIT_FOR}.$API_NOTE"
    "nohup bash scripts/run.sh -n judge_api > outputs/logs/judge_api.out 2>&1 &"
    "# then rescore and reanalyse with both judges' files:"
    "bash scripts/pipeline.sh --rerun-from score --exps $EXPS"
    "# after job $ANALYZE_ID (analyze) ends: sync the offline W&B runs$WANDB_NOTE"
    "bash jobs/07_wandb_sync.sh"
)
echo ""
echo "Login-node commands (not run: compute nodes may have no internet):"
printf '  %s\n' "${LOGIN[@]}"

if $DRY_RUN; then
    echo ""
    echo "(dry run: nothing submitted, no file changed)"
    exit 0
fi

# outputs/JOBS.md: one section per submission
STAGES=$(echo "judge score analyze" | sed "s/.*\($FROM\)/\1/; s/ / -> /g")
DIRTY=$(git status --porcelain | awk '{print $2}' | paste -sd' ' -)
{
    echo ""
    echo "## $(date '+%F %H:%M %Z'): pipeline $STAGES for $EXPS"
    echo ""
    echo "**Code:** commit \`$(git rev-parse --short HEAD)\`${DIRTY:+, uncommitted changes: $DIRTY}. Command: \`$COMMAND_LINE\`."
    echo "The jobs read the checkout when they start."
    echo ""
    echo '```text'
    printf '%s\n' "${GRAPH[@]}"
    echo '```'
    echo ""
    echo "Login-node commands (not run by the pipeline):"
    echo ""
    echo '```sh'
    printf '%s\n' "${LOGIN[@]}"
    echo '```'
} >> outputs/JOBS.md
echo ""
echo "Appended the dependency graph to outputs/JOBS.md"
