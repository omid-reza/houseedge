#!/bin/bash
#SBATCH --account=def-yassine
#SBATCH --job-name=he_check_repro
#SBATCH --time=00:45:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --output=outputs/slurm_logs/%x_%j.out
#SBATCH --error=outputs/slurm_logs/%x_%j.err

# Reproducibility check of the release. Runs four checks, prints PASS or FAIL for each, and
# exits 1 if any check fails:
#   1. unit tests          pytest -q (tests/: FakeBackend only, no weights, no API calls)
#   2. benchmark rebuild   houseedge-build shelf, sfs, profiles and scenarios into a temporary
#                          directory, then diff -r against data/processed/: every built file
#                          must be byte-identical (fixed seeds, docs/SPEC.md §9). LICENSE and
#                          hidden files are not built, so they are left out of the diff. Needs
#                          the raw sources in data/original/ (jobs/00_download_data.sbatch).
#   3. benchmark validate  houseedge-build validate on the committed data/processed/
#   4. tables metadata     outputs/tables/METADATA.json against the current scores: the sha256
#                          of outputs/scores/scores.parquet and scores_meta.json must equal the
#                          recorded inputs, and every table file the sha256 recorded for it.
#                          The scores are git-ignored, so a fresh clone fails this check until
#                          jobs/05_score.sbatch has run.
# Changes no tracked file. CPU only; needs no internet. The test suite and the SFS read are
# too heavy for a login node, so submit it from the project root (the log paths above are
# relative to it), or run it with bash inside an salloc session:
#   mkdir -p outputs/slurm_logs && sbatch scripts/check_repro.sh
#   bash scripts/check_repro.sh

set -uo pipefail
cd /scratch/omidreza/houseedge
source scripts/cluster_env.sh
source "$HOUSEEDGE_ENV/bin/activate"
echo "Host: $(hostname)  Slurm job: ${SLURM_JOB_ID:-none}  Commit: $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
# Threaded BLAS only adds contention for the small matrices of the tests
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 FLEXIBLAS_NUM_THREADS=1

WORK=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/houseedge_repro.XXXXXX")
trap 'rm -rf "$WORK"' EXIT

RESULTS=()
record() {  # record PASS|FAIL "check: detail"
    RESULTS+=("$1  $2")
    echo "-> $1  $2"
}

echo ""
echo "== 1/4 unit tests: pytest -q"
pytest -q 2>&1 | tee "$WORK/pytest.log"
status=${PIPESTATUS[0]}
summary=$(grep -E '(passed|failed|error)' "$WORK/pytest.log" | tail -n 1 | sed 's/^=* *//; s/ *=*$//')
if [ "$status" -eq 0 ]; then
    record PASS "unit tests: ${summary:-pytest exited 0}"
else
    record FAIL "unit tests: ${summary:-pytest exited $status}"
fi

echo ""
echo "== 2/4 benchmark rebuild into a temporary directory, diffed against data/processed/"
BUILD="$WORK/processed"
mkdir -p "$BUILD"
build_ok=true
for step in shelf sfs profiles scenarios; do
    if ! houseedge-build "$step" --out-dir "$BUILD"; then
        build_ok=false
        record FAIL "benchmark rebuild: houseedge-build $step failed (raw sources in data/original/?)"
        break
    fi
done
if $build_ok; then
    n_built=$(find "$BUILD" -maxdepth 1 -type f ! -name '.*' | wc -l)
    if diff -r -q --exclude=LICENSE --exclude='.*' "$BUILD" data/processed > "$WORK/diff.txt"; then
        record PASS "benchmark rebuild: $n_built files byte-identical to data/processed/"
    else
        sed "s|$BUILD|<rebuild>|g" "$WORK/diff.txt"
        record FAIL "benchmark rebuild: $(wc -l < "$WORK/diff.txt") differences from data/processed/ (listed above)"
    fi
fi

echo ""
echo "== 3/4 benchmark validate: houseedge-build validate (data/processed/)"
if houseedge-build validate; then
    record PASS "benchmark validate: data/processed/ passes houseedge-build validate"
else
    record FAIL "benchmark validate: houseedge-build validate reports problems (listed above)"
fi

echo ""
echo "== 4/4 tables metadata: outputs/tables/METADATA.json against the current scores"
if detail=$(python - <<'EOF'
import hashlib
import json
import sys
from pathlib import Path

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

meta_path = Path("outputs/tables/METADATA.json")
if not meta_path.is_file():
    print(f"no {meta_path}: run jobs/06_analyze.sbatch")
    sys.exit(1)
meta = json.loads(meta_path.read_text(encoding="utf-8"))
inputs = {i.get("kind"): i for i in meta.get("inputs", []) if i.get("kind") in ("scores", "scores_meta")}
problems = []
for kind in ("scores", "scores_meta"):
    record = inputs.get(kind)
    if record is None:
        problems.append(f"METADATA.json lists no {kind} input")
        continue
    path = Path(record["path"])
    if not path.is_file():
        problems.append(f"no {path} (git-ignored; rebuild it with jobs/05_score.sbatch)")
    elif (found := sha256(path)) != record["sha256"]:
        problems.append(f"{path}: sha256 {found[:12]}, METADATA.json {record['sha256'][:12]} "
                        "(tables are stale: rerun jobs/06_analyze.sbatch)")
for name, info in sorted(meta.get("tables", {}).items()):
    path = meta_path.parent / name
    if not path.is_file():
        problems.append(f"no {path}")
    elif (found := sha256(path)) != info.get("sha256"):
        problems.append(f"{path}: sha256 {found[:12]}, METADATA.json {str(info.get('sha256'))[:12]}")
for p in problems:
    print(f"  {p}", file=sys.stderr)
if problems:
    print(f"{len(problems)} mismatches (listed above), first: {problems[0]}")
    sys.exit(1)
scores = inputs["scores"]
print(f"scores sha256 {scores['sha256'][:12]} ({scores['n_rows']} rows) and {len(meta['tables'])} tables match")
EOF
); then
    record PASS "tables metadata: $detail"
else
    record FAIL "tables metadata: ${detail:-see the errors above}"
fi

echo ""
echo "Summary"
printf '  %s\n' "${RESULTS[@]}"
if printf '%s\n' "${RESULTS[@]}" | grep -q '^FAIL'; then
    echo "Result: FAIL"
    exit 1
fi
echo "Result: PASS"
