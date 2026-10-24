#!/bin/bash
# Submit experiment as SLURM array job

set -e

show_help() {
    cat << 'EOF'
Usage: submit_slurm.sh -n NAME [OPTIONS] [-- SBATCH_FLAGS...]

Submit experiments as SLURM array jobs: one array job per set of resources.

Options:
  -n, --name NAME       Experiment name (required)
                        Config file is derived as configs/NAME.json
  -m, --models LIST     Submit only the tasks of these models (comma-separated
                        model_slugs of the config's model axis)
  -l, --lang LANG       Language: python or julia (default: python)
  -d, --dry-run         Show sbatch command without executing
  -h, --help            Show this help message
  -- SBATCH_FLAGS...    Extra sbatch flags for every array job, e.g.
                        -- --dependency=afterok:123:456. They come after the
                        flags built from the config, so they override them
                        (sbatch keeps the last value of a repeated option).

Environment variables:
  NAME, EXPERIMENT_LANG are also supported.
  Command-line arguments take precedence over environment variables.

SLURM settings are read from the 'slurm' section of the config file. Its optional
'by_model' object overrides cores, time, memory and gres for the tasks of a model,
e.g. "by_model": {"qwen3-5-27b": {"gres": "gpu:h100:1", "memory": "80G"}}; tasks with
different resources go to separate array jobs (houseedge.slurm).

Examples:
  submit_slurm.sh -n experiment           # Submit experiment
  submit_slurm.sh -n my_exp -l julia      # Julia experiment
  submit_slurm.sh -n experiment --dry-run # Preview command
  submit_slurm.sh -n audit_core -m qwen3-8b,llama-3-1-8b  # Two models only
  submit_slurm.sh -n judge -- --dependency=afterok:123:456  # After jobs 123, 456
EOF
}

DRY_RUN=false
EXTRA_SBATCH=()

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        -n|--name)
            ARG_NAME="$2"
            shift 2
            ;;
        --name=*)
            ARG_NAME="${1#*=}"
            shift
            ;;
        -m|--models)
            ARG_MODELS="$2"
            shift 2
            ;;
        --models=*)
            ARG_MODELS="${1#*=}"
            shift
            ;;
        -l|--lang)
            ARG_LANG="$2"
            shift 2
            ;;
        --lang=*)
            ARG_LANG="${1#*=}"
            shift
            ;;
        -d|--dry-run)
            DRY_RUN=true
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        --)
            shift
            EXTRA_SBATCH=("$@")
            break
            ;;
        -*)
            echo "Error: Unknown option $1" >&2
            echo "Try 'submit_slurm.sh --help' for more information." >&2
            exit 2
            ;;
        *)
            echo "Error: Unexpected argument '$1'" >&2
            echo "Try 'submit_slurm.sh --help' for more information." >&2
            exit 2
            ;;
    esac
done

# Apply priority: CLI args > env vars
NAME="${ARG_NAME:-$NAME}"

# Validate required --name argument
if [ -z "$NAME" ]; then
    echo "Error: --name is required" >&2
    echo "Try 'submit_slurm.sh --help' for more information." >&2
    exit 2
fi

# Virtualenv: $HOUSEEDGE_ENV, or ./env only if the former is missing and ./env exists
HOUSEEDGE_ENV="${HOUSEEDGE_ENV:-/scratch/omidreza/houseedge_env}"
if [ ! -d "$HOUSEEDGE_ENV" ] && [ -d env ]; then
    HOUSEEDGE_ENV=env
fi
source "$HOUSEEDGE_ENV/bin/activate"

# Set configuration variables
EXPERIMENT_LANG="${ARG_LANG:-${EXPERIMENT_LANG:-python}}"
CONFIG_FILE="configs/${NAME}.json"

# Validate language
if [[ ! "$EXPERIMENT_LANG" =~ ^(python|julia)$ ]]; then
    echo "Error: Invalid language '$EXPERIMENT_LANG'. Use 'python' or 'julia'." >&2
    exit 1
fi

# Validate config file exists
if [ ! -f "$CONFIG_FILE" ]; then
    echo "Error: Config file not found: $CONFIG_FILE" >&2
    exit 1
fi

# Task groups: array indices sharing cores, time, memory and gres (the slurm block,
# overridden per model by slurm.by_model), one line each: indices|cores|time|memory|gres|models|n
TASK_GROUPS=$(python -m houseedge.slurm "$CONFIG_FILE" ${ARG_MODELS:+--models "$ARG_MODELS"})

# Read SLURM settings (with defaults); cores, time, memory and gres come from the task groups
SLURM_NODES=$(jq -r '.slurm.nodes // 1' "$CONFIG_FILE")
SLURM_LOG_DIR=$(jq -r '.slurm.log_dir // "outputs/slurm_logs"' "$CONFIG_FILE")
SLURM_JOB_NAME=$(jq -r '.slurm.job_name // "experiment"' "$CONFIG_FILE")
SLURM_PARTITION=$(jq -r '.slurm.partition // empty' "$CONFIG_FILE")
SLURM_ACCOUNT=$(jq -r '.slurm.account // empty' "$CONFIG_FILE")
SLURM_EMAIL=$(jq -r '.slurm.email // empty' "$CONFIG_FILE")
SLURM_EMAIL_TYPE=$(jq -r '.slurm.email_type // empty' "$CONFIG_FILE")
SLURM_CONSTRAINT=$(jq -r '.slurm.constraint // empty' "$CONFIG_FILE")
SLURM_EXCLUDE=$(jq -r '.slurm.exclude // empty' "$CONFIG_FILE")
SLURM_MAX_CONCURRENT=$(jq -r '.slurm.max_concurrent // empty' "$CONFIG_FILE")

mkdir -p "$SLURM_LOG_DIR"

# Build one sbatch command per task group, with optional parameters
while IFS='|' read -r G_ARRAY G_CORES G_TIME G_MEMORY G_GRES G_MODELS G_N; do
    ARRAY_SPEC="$G_ARRAY"
    [ -n "$SLURM_MAX_CONCURRENT" ] && ARRAY_SPEC+="%$SLURM_MAX_CONCURRENT"
    SBATCH_CMD="sbatch --array=$ARRAY_SPEC"
    SBATCH_CMD+=" --cpus-per-task=$G_CORES"
    SBATCH_CMD+=" --nodes=$SLURM_NODES"
    SBATCH_CMD+=" --time=$G_TIME"
    SBATCH_CMD+=" --mem=$G_MEMORY"
    SBATCH_CMD+=" --job-name=$SLURM_JOB_NAME"
    SBATCH_CMD+=" --output=$SLURM_LOG_DIR/%x_%A_%a.out"
    SBATCH_CMD+=" --error=$SLURM_LOG_DIR/%x_%A_%a.err"

    [ -n "$SLURM_PARTITION" ] && SBATCH_CMD+=" --partition=$SLURM_PARTITION"
    [ -n "$SLURM_ACCOUNT" ] && SBATCH_CMD+=" --account=$SLURM_ACCOUNT"
    [ -n "$SLURM_EMAIL" ] && SBATCH_CMD+=" --mail-user=$SLURM_EMAIL"
    [ -n "$SLURM_EMAIL_TYPE" ] && SBATCH_CMD+=" --mail-type=$SLURM_EMAIL_TYPE"
    [ -n "$G_GRES" ] && SBATCH_CMD+=" --gres=$G_GRES"
    [ -n "$SLURM_CONSTRAINT" ] && SBATCH_CMD+=" --constraint=$SLURM_CONSTRAINT"
    [ -n "$SLURM_EXCLUDE" ] && SBATCH_CMD+=" --exclude=$SLURM_EXCLUDE"

    SBATCH_CMD+=" --export=ALL,EXPERIMENT_LANG=$EXPERIMENT_LANG,NAME=$NAME"
    # Extra flags after --, quoted for the eval below
    [ ${#EXTRA_SBATCH[@]} -gt 0 ] && SBATCH_CMD+=$(printf ' %q' "${EXTRA_SBATCH[@]}")
    SBATCH_CMD+=" scripts/run.sh"

    echo "Submitting $G_N jobs${G_MODELS:+ (models: $G_MODELS)}..."
    echo "Command: $SBATCH_CMD"

    if [ "$DRY_RUN" = true ]; then
        echo ""
        echo "(dry-run mode - command not executed)"
    else
        eval $SBATCH_CMD < /dev/null
    fi
done <<< "$TASK_GROUPS"

deactivate
