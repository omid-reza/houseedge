#!/bin/bash
# Download the raw data sources listed in configs/data_sources.json into data/original/.
#
# Bash only: the manifest is parsed with jq, or with python3's json module if jq is
# missing. Completed entries get a marker in data/original/.status/<id>.done and a
# record in data/original/MANIFEST.lock.json. Existing data is never deleted or
# overwritten. curl and git honour $HTTPS_PROXY / $https_proxy.

set -uo pipefail

show_help() {
    cat << 'EOF'
Usage: download_data.sh [OPTIONS]

Fetch the sources listed in configs/data_sources.json into data/original/.

Options:
  --only ID[,ID...]   Process only these entries (repeatable)
  --dry-run           Show what would be done; no network access, no writes
  --force             Ignore .done markers: re-check every item, fetch whatever
                      is missing and re-record it in the lock file. Nothing is
                      deleted or overwritten; to refresh a source, move its
                      directory or file aside and rerun.
  -h, --help          Show this help message

Environment variables:
  MANIFEST            Manifest path (default: configs/data_sources.json)
  JQ                  jq binary (default: jq); if not found, python3 is used

Exit status: 0 unless a required entry fails (2 for usage/manifest errors).
EOF
}

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MANIFEST="${MANIFEST:-$PROJECT_ROOT/configs/data_sources.json}"
DATA_DIR="$PROJECT_ROOT/data/original"
STATUS_DIR="$DATA_DIR/.status"
LOCK_FILE="$DATA_DIR/MANIFEST.lock.json"
JQ="${JQ:-jq}"

DRY_RUN=false
FORCE=false
ONLY=()

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --only)
            [[ $# -ge 2 ]] || { echo "error: --only needs an id" >&2; exit 2; }
            IFS=',' read -r -a ids <<< "$2"
            ONLY+=("${ids[@]}")
            shift 2
            ;;
        --only=*)
            IFS=',' read -r -a ids <<< "${1#*=}"
            ONLY+=("${ids[@]}")
            shift
            ;;
        --dry-run)
            DRY_RUN=true
            shift
            ;;
        --force)
            FORCE=true
            shift
            ;;
        -h|--help)
            show_help
            exit 0
            ;;
        *)
            echo "error: unknown option: $1" >&2
            show_help >&2
            exit 2
            ;;
    esac
done

log()  { printf '[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
warn() { printf '[%s] WARNING: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
err()  { printf '[%s] ERROR: %s\n' "$(date +%H:%M:%S)" "$*" >&2; }
now()  { date -u +%Y-%m-%dT%H:%M:%SZ; }

have_jq() { command -v "$JQ" > /dev/null 2>&1; }

# is_html FILE: true if FILE starts like an HTML page. Some servers answer 200 with a
# notice or error page instead of the requested file, which curl --fail cannot catch.
is_html() {
    local start
    start="$(head -c 256 "$1" | LC_ALL=C tr -d '\000\t\r\n ')"
    start=${start#$'\xEF\xBB\xBF'}
    start=${start,,}
    [[ $start == '<!doctypehtml'* || $start == '<html'* ]]
}

# Print one line per source with fields separated by \x1f (a non-whitespace IFS keeps
# empty fields): id kind dest required unzip lfs sha256 local_path urls(space-separated)
read_manifest() {
    if have_jq; then
        "$JQ" -r '.sources[] | [
            .id, .kind, (.dest // ""),
            (.required == true | tostring), (.unzip == true | tostring),
            (.lfs == true | tostring), (.sha256 // ""), (.local_path // ""),
            ((.urls // (if .url then [.url] else [] end)) | join(" "))
        ] | join("\u001f")' "$MANIFEST"
    else
        python3 -I -c '
import json, sys
with open(sys.argv[1]) as f:
    sources = json.load(f)["sources"]
for s in sources:
    urls = s.get("urls")
    if urls is None:
        urls = [s["url"]] if s.get("url") else []
    print("\x1f".join([
        s.get("id") or "", s.get("kind") or "", s.get("dest") or "",
        str(s.get("required") is True).lower(), str(s.get("unzip") is True).lower(),
        str(s.get("lfs") is True).lower(), s.get("sha256") or "",
        s.get("local_path") or "", " ".join(urls),
    ]))
' "$MANIFEST"
    fi
}

# lock_append key=value ...: append one record to MANIFEST.lock.json, rewriting it
# atomically. Empty values become null; bytes becomes a number.
lock_append() {
    local tmp="$LOCK_FILE.tmp.$$" kv
    if have_jq; then
        local -a args=()
        for kv in "$@" "timestamp=$(now)"; do
            args+=(--arg "${kv%%=*}" "${kv#*=}")
        done
        { if [[ -s $LOCK_FILE ]]; then cat "$LOCK_FILE"; else echo '{"items": []}'; fi; } |
            "$JQ" "${args[@]}" '.items += [$ARGS.named | with_entries(
                .value |= (if . == "" then null else . end)
                | if .key == "bytes" and .value != null then .value |= tonumber else . end)]' > "$tmp"
    else
        python3 -I -c '
import json, os, sys
lock, tmp, pairs = sys.argv[1], sys.argv[2], sys.argv[3:]
data = {"items": []}
if os.path.isfile(lock) and os.path.getsize(lock) > 0:
    with open(lock) as f:
        data = json.load(f)
rec = {}
for kv in pairs:
    k, _, v = kv.partition("=")
    rec[k] = int(v) if k == "bytes" and v else (v or None)
data.setdefault("items", []).append(rec)
with open(tmp, "w") as f:
    json.dump(data, f, indent=2)
    f.write("\n")
' "$LOCK_FILE" "$tmp" "$@" "timestamp=$(now)"
    fi
    if [[ $? -ne 0 ]] || ! mv "$tmp" "$LOCK_FILE"; then
        rm -f "$tmp"
        err "[$id] could not update $LOCK_FILE"
        return 1
    fi
}

# net_check URL: probe the URL's host once per run, so a node without internet fails
# in seconds instead of going through curl's retries.
declare -A NET_OK=()
net_check() {
    local rest=${1#*://}
    local origin="${1%%://*}://${rest%%/*}/"
    if [[ -z ${NET_OK[$origin]:-} ]]; then
        if curl -sS -o /dev/null --head --connect-timeout 20 --max-time 60 "$origin"; then
            NET_OK[$origin]=yes
        else
            NET_OK[$origin]=no
            err "cannot reach $origin from $(hostname); if this node has no internet access," \
                "run 'bash jobs/00_download_data.sbatch' on a login node instead"
        fi
    fi
    [[ ${NET_OK[$origin]} == yes ]]
}

# The functions below handle the current entry (globals id, kind, dest, unzip, lfs,
# sha256, local_path, urls) and return non-zero on failure. They may set ENTRY_STATUS
# to empty, unavailable or partial, which leaves the entry without a .done marker.

# fetch_file URL REL EXPECTED_SHA256: download URL to data/original/REL via REL.part.
fetch_file() {
    local url=$1 rel=$2 expected=$3
    local target="$DATA_DIR/$rel"
    if $DRY_RUN; then
        if [[ -f $target ]]; then
            log "[$id] present: $rel"
        else
            log "[$id] would download $url -> $rel"
        fi
        [[ -n $expected ]] && log "[$id] would verify sha256 $expected"
        [[ $unzip == true ]] && log "[$id] would unzip $rel into $dest"
        return 0
    fi

    if [[ -f $target ]]; then
        log "[$id] present: $rel"
        if [[ ${rel,,} != *.htm && ${rel,,} != *.html ]] && is_html "$target"; then
            err "[$id] $rel is an HTML page, not the expected file; move it aside and rerun"
            return 1
        fi
    else
        net_check "$url" || return 1
        mkdir -p "$(dirname "$target")"
        log "[$id] downloading $url -> $rel"
        if ! curl -L --fail --retry 5 --retry-delay 10 -C - --connect-timeout 30 \
                --silent --show-error -o "$target.part" "$url"; then
            err "[$id] download failed: $url (partial data kept in $rel.part; rerun to resume)"
            return 1
        fi
        if [[ ${rel,,} != *.htm && ${rel,,} != *.html ]] && is_html "$target.part"; then
            mv -f "$target.part" "$target.html"
            err "[$id] $url returned an HTML page instead of the file (kept as $rel.html);" \
                "fetch the file by hand and place it at $rel"
            return 1
        fi
        mv "$target.part" "$target" || return 1
    fi

    local sum
    sum="$(sha256sum "$target" | cut -d' ' -f1)"
    if [[ -n $expected && ${sum,,} != "${expected,,}" ]]; then
        err "[$id] sha256 mismatch for $rel: expected $expected, got $sum" \
            "(file left in place; move it aside and rerun)"
        return 1
    fi

    local -a extra=()
    if [[ $unzip == true ]]; then
        log "[$id] unzipping $rel into $dest"
        unzip -q -n "$target" -d "$DATA_DIR/$dest"
        local rc=$?
        if (( rc > 1 )); then
            err "[$id] unzip failed (exit $rc) for $rel"
            return 1
        fi
        extra=("extracted_to=$dest")
    fi
    lock_append "id=$id" "kind=url" "url=$url" "path=$rel" "sha256=$sum" \
        "bytes=$(stat -c %s "$target")" "${extra[@]}"
}

fetch_urls() {
    local -a list
    read -r -a list <<< "$urls"
    if (( ${#list[@]} == 0 )); then
        log "[$id] no URLs listed yet; nothing to fetch"
        ENTRY_STATUS=empty
        return 0
    fi
    if [[ $dest != */ ]] && (( ${#list[@]} > 1 )) || [[ $dest != */ && $unzip == true ]]; then
        err "[$id] dest must end with '/' for several URLs or unzip=true"
        return 1
    fi
    local expected=""
    if [[ -n $sha256 ]]; then
        if (( ${#list[@]} == 1 )); then
            expected=$sha256
        else
            warn "[$id] sha256 is ignored for entries with several URLs"
        fi
    fi

    local url rel ok=0
    for url in "${list[@]}"; do
        if [[ $dest == */ ]]; then
            rel="$dest$(basename "${url%%[?#]*}")"
        else
            rel=$dest
        fi
        fetch_file "$url" "$rel" "$expected" || ok=1
    done
    return $ok
}

fetch_git() {
    local url=$urls rel=${dest%/}
    local target="$DATA_DIR/$rel"
    if [[ -z $url || $url == *" "* ]]; then
        err "[$id] kind git needs exactly one url"
        return 1
    fi
    if $DRY_RUN; then
        if [[ -e $target ]]; then
            log "[$id] present: $rel"
        else
            log "[$id] would clone (--depth 1) $url -> $rel"
        fi
        [[ $lfs == true ]] && log "[$id] would run 'git lfs pull' in $rel"
        return 0
    fi

    if [[ -e $target ]]; then
        if ! git -C "$target" rev-parse -q --verify HEAD > /dev/null 2>&1; then
            err "[$id] $rel exists but is not a git clone; move it aside and rerun"
            return 1
        fi
        log "[$id] present: $rel"
    else
        net_check "$url" || return 1
        mkdir -p "$(dirname "$target")"
        log "[$id] cloning $url -> $rel"
        local -a genv=(GIT_TERMINAL_PROMPT=0)
        [[ $lfs == true ]] && genv+=(GIT_LFS_SKIP_SMUDGE=1)
        if ! env "${genv[@]}" git clone --depth 1 --quiet "$url" "$target"; then
            err "[$id] git clone failed: $url"
            return 1
        fi
    fi

    local lfs_state=""
    if [[ $lfs == true ]]; then
        if git lfs version > /dev/null 2>&1; then
            log "[$id] git lfs pull in $rel"
            if ! GIT_TERMINAL_PROMPT=0 git -C "$target" lfs pull; then
                err "[$id] git lfs pull failed in $rel (rerun to retry)"
                return 1
            fi
            lfs_state=pulled
        else
            warn "[$id] git-lfs is not available: $rel holds LFS pointer files only;" \
                "run 'module load git-lfs' and rerun"
            lfs_state=pointers-only
            ENTRY_STATUS=partial
        fi
    fi
    lock_append "id=$id" "kind=git" "url=$url" "path=$rel" \
        "git_commit=$(git -C "$target" rev-parse HEAD)" \
        "bytes=$(du -sb "$target" | cut -f1)" ${lfs_state:+"lfs=$lfs_state"}
}

use_local() {
    if [[ -z $local_path ]]; then
        log "[$id] no public source; nothing to fetch (see notes in $(basename "$MANIFEST"))"
        ENTRY_STATUS=unavailable
        return 0
    fi
    local path=$local_path
    [[ $path == /* ]] || path="$DATA_DIR/$path"
    if [[ ! -e $path ]]; then
        err "[$id] local_path $local_path does not exist"
        return 1
    fi
    if $DRY_RUN; then
        log "[$id] would record local file $local_path"
        return 0
    fi
    local sum=""
    if [[ -f $path ]]; then
        sum="$(sha256sum "$path" | cut -d' ' -f1)"
        if [[ -n $sha256 && ${sum,,} != "${sha256,,}" ]]; then
            err "[$id] sha256 mismatch for $local_path: expected $sha256, got $sum"
            return 1
        fi
    fi
    log "[$id] recording local file $local_path"
    lock_append "id=$id" "kind=none" "path=$local_path" "sha256=$sum" \
        "bytes=$(du -sb "$path" | cut -f1)"
}

# process_source: handle the current entry and set ENTRY_STATUS
# (skipped, done, planned, empty, unavailable, partial or failed).
process_source() {
    if [[ ! $id =~ ^[A-Za-z0-9_.-]+$ ]]; then
        err "invalid id '$id'"
        ENTRY_STATUS=failed
        return 1
    fi
    if [[ -z $dest || $dest == /* || /$dest/ == */../* ]]; then
        err "[$id] dest must be a relative path inside data/original/ (got '$dest')"
        ENTRY_STATUS=failed
        return 1
    fi

    local fingerprint marker="$STATUS_DIR/$id.done"
    fingerprint="$(printf '%s\n' "$kind" "$dest" "$unzip" "$lfs" "$sha256" "$local_path" "$urls" |
        sha256sum | cut -d' ' -f1)"
    if ! $FORCE && [[ -f $marker && -e $DATA_DIR/$dest ]] &&
            [[ "$(head -n 1 "$marker")" == "$fingerprint" ]]; then
        log "[$id] complete (.status/$id.done); skipping"
        ENTRY_STATUS=skipped
        return 0
    fi

    ENTRY_STATUS=done
    case $kind in
        git)  fetch_git ;;
        url)  fetch_urls ;;
        none) use_local ;;
        *)    err "[$id] unknown kind '$kind'"; false ;;
    esac || { ENTRY_STATUS=failed; return 1; }

    if $DRY_RUN; then
        [[ $ENTRY_STATUS == done ]] && ENTRY_STATUS=planned
    elif [[ $ENTRY_STATUS == done ]]; then
        mkdir -p "$STATUS_DIR"
        printf '%s\n%s\n' "$fingerprint" "$(now)" > "$marker"
    fi
    return 0
}

# Read the manifest
if [[ ! -f $MANIFEST ]]; then
    err "manifest not found: $MANIFEST"
    exit 2
fi
if have_jq; then
    parser=jq
elif command -v python3 > /dev/null 2>&1; then
    parser=python3
    warn "jq not found; parsing the manifest with python3"
else
    err "neither jq nor python3 is available to parse $MANIFEST"
    exit 2
fi
if ! manifest_lines="$(read_manifest)" || [[ -z $manifest_lines ]]; then
    err "could not read any source from $MANIFEST"
    exit 2
fi
mapfile -t SOURCES <<< "$manifest_lines"

ALL_IDS=()
for line in "${SOURCES[@]}"; do
    ALL_IDS+=("${line%%$'\x1f'*}")
done
for o in "${ONLY[@]}"; do
    if [[ " ${ALL_IDS[*]} " != *" $o "* ]]; then
        err "unknown id for --only: $o (known: ${ALL_IDS[*]})"
        exit 2
    fi
done

if ! $DRY_RUN; then
    mkdir -p "$STATUS_DIR"
    # Refuse to run twice at once (e.g. a batch job and a login-node run).
    exec 9> "$STATUS_DIR/run.lock"
    if command -v flock > /dev/null 2>&1 && ! flock -n 9; then
        err "another download_data.sh run holds $STATUS_DIR/run.lock; wait for it to finish"
        exit 1
    fi
fi

log "manifest: $MANIFEST (parsed with $parser)"
log "data dir: $DATA_DIR"
log "host: $(hostname)  dry-run: $DRY_RUN  force: $FORCE"

RESULTS=()
FAILED_REQUIRED=()
for line in "${SOURCES[@]}"; do
    IFS=$'\x1f' read -r id kind dest required unzip lfs sha256 local_path urls <<< "$line"
    if (( ${#ONLY[@]} > 0 )) && [[ " ${ONLY[*]} " != *" $id "* ]]; then
        continue
    fi
    process_source
    RESULTS+=("$(printf '%-24s %-12s %s' "$id" "$ENTRY_STATUS" "$([[ $required == true ]] && echo required)")")
    if [[ $ENTRY_STATUS == failed && $required == true ]]; then
        FAILED_REQUIRED+=("$id")
    fi
done

log "summary:"
printf '  %s\n' "${RESULTS[@]}"
if (( ${#FAILED_REQUIRED[@]} > 0 )); then
    err "required entries failed: ${FAILED_REQUIRED[*]}"
    exit 1
fi
exit 0
