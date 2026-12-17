#!/usr/bin/env bash
# On the MAC: bring the hand-token results back and check they all arrived.
#   bash pull.sh user@HOST [PORT] [SSH_KEY]          (WEIGHTS=1 also brings best.pt, about 160 MB a run)
# Results land in pipeline3/private/runs/<run>/ (git-ignored): config.json, log.jsonl and the
# score files (numbers only). Every file is compared by checksum before the pod may be wiped.
set -euo pipefail
HOST="${1:?usage: pull.sh user@host [port] [ssh_key]}"
PORT="${2:-22}"
KEY="${3:-}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new${KEY:+ -i $KEY}"
HERE="$(cd "$(dirname "$0")" && pwd)"
OUT="${HT_RUNS:-$HERE/../../private/runs}"
mkdir -p "$OUT"
fail() { echo "!! $*"; echo "!! do NOT wipe the pod yet. Fix this and run pull.sh again."; exit 1; }
INC=(--include '*/' --include 'config.json' --include 'log.jsonl' --include 'scores_*.parquet')
[ "${WEIGHTS:-0}" = 1 ] && INC+=(--include 'best.pt')
rsync -az "${INC[@]}" --exclude '*' -e "$SSH" "$HOST:p3/runs/" "$OUT/" || fail "the results did not copy"
rsync -az -e "$SSH" "$HOST:p3.log" "$OUT/pod-$(date +%Y%m%d-%H%M).log" || true
names="-name config.json -o -name log.jsonl -o -name 'scores_*.parquet'"
[ "${WEIGHTS:-0}" = 1 ] && names="$names -o -name best.pt"
sums="$($SSH "$HOST" "cd p3/runs && find . -type f \\( $names \\) -exec sha256sum {} +")" || fail "could not list the results on the pod"
if [ -n "$sums" ]; then
  bad="$(cd "$OUT" && printf '%s\n' "$sums" | shasum -a 256 -c - 2>/dev/null | grep -v ': OK$' || true)"
  [ -z "$bad" ] || { printf '%s\n' "$bad"; fail "these results did not reach this Mac"; }
fi
state="$($SSH "$HOST" 'cd p3/runs && r=$(ls *.running 2>/dev/null | sed "s/.running//" | tr "\n" " "); echo "running: ${r:-none}"')" || fail "could not read the run state"
echo "here: $(find "$OUT" -name 'scores_*.parquet' | wc -l | tr -d ' ') score files in $(find "$OUT" -name config.json | wc -l | tr -d ' ') runs; on the pod: $state"
case "$state" in
  "running: none"*) echo "everything finished on the pod is here and the checksums match. Wipe with: bash ~/p3/handtoken/pod/wipe.sh" ;;
  *) echo "a stage is still running, or failed part way (ssh ... 'tail ~/p3.log'): pull again when it ends." ;;
esac
