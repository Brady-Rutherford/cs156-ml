#!/usr/bin/env bash
# On the MAC: bring the pod's results back, and say whether they all arrived.
#   bash pull.sh user@HOST [PORT] [SSH_KEY]
# Results land in pipeline2/private/pod/out (gitignored), the pod's log in private/pod/logs.
# Every finished result on the pod must match this Mac's copy by checksum before the pod is wiped.
set -euo pipefail
HOST="${1:?usage: pull.sh user@host [port] [ssh_key]}"
PORT="${2:-22}"
KEY="${3:-}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new${KEY:+ -i $KEY}"
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="${P2_WORK:-$HERE/../private/pod}"
mkdir -p "$WORK/out" "$WORK/logs"
fail() { echo "!! $*"; echo "!! do NOT wipe the pod yet. Fix this and run pull.sh again."; exit 1; }

# Unfinished work (a scoring job's progress, a job being written) stays on the pod.
rsync -az --exclude '*.tmp*' --exclude '*.partial' --exclude '*.running' -e "$SSH" "$HOST:p2/out/" "$WORK/out/" || fail "the results did not copy"
rsync -az -e "$SSH" "$HOST:p2.log" "$WORK/logs/pod-$(date +%Y%m%d-%H%M).log" || true

sums="$($SSH "$HOST" "cd p2/out && find . -type f -size +0c ! -name '*.tmp*' ! -name '*.partial' ! -name run.log -exec sha256sum {} +")" \
  || fail "could not list the results on the pod"
if [ -n "$sums" ]; then
  bad="$(cd "$WORK/out" && printf '%s\n' "$sums" | shasum -a 256 -c - 2>/dev/null | grep -v ': OK$' || true)"
  [ -z "$bad" ] || { printf '%s\n' "$bad"; fail "these results did not reach this Mac"; }
fi
state="$($SSH "$HOST" 'cd p2/out && r=$(ls *.running 2>/dev/null | sed "s/.running//" | tr "\n" " "); d=$(ls *.done 2>/dev/null | sed "s/.done//" | tr "\n" " "); echo "running: ${r:-none}| jobs finished for: ${d:-none}"')" \
  || fail "could not read the run's state on the pod"
echo "results here: $(find "$WORK/out" -name '*.out.json' | wc -l | tr -d ' ') job outputs, $(find "$WORK/out" -name 'like_check_*.json' | wc -l | tr -d ' ') like checks"
echo "on the pod: $state"
case "$state" in
  "running: none"*) echo "everything finished on the pod is here, and the checksums match."
     echo "Wipe (bash ~/brady-gpt/pod/wipe.sh; rm -rf ~/p2 ~/p2*.log) only when no stage is left to run." ;;
  *) echo "a stage is still running, or failed part way (ssh ... 'tail ~/p2.log'): pull again when it ends." ;;
esac
