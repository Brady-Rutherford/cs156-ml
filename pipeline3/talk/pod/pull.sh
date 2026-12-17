#!/usr/bin/env bash
# On the MAC: bring the pretrained lip-sync outputs back and check they all arrived.
#   bash pipeline3/talk/pod/pull.sh user@HOST PORT [SSH_KEY]
# Into pipeline3/private/talk/lipsync/out/ (git-ignored): <model>/<person>/<variant>/
# AIGEN_*_raw.mp4 (the pretrained output, for talk.lipsync project), AIGEN_*_preview.mp4 (the
# same with a visible label), manifest.jsonl; env_*.txt and weights_sha256.txt; the run log.
# Every file must match by checksum before wipe.sh.
set -euo pipefail
HOST="${1:?usage: pull.sh user@host [port] [ssh_key]}"
PORT="${2:-22}"
KEY="${3:-}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new${KEY:+ -i $KEY}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HERE/../private/talk/lipsync/out"
mkdir -p "$DEST"
fail() { echo "!! $*"; echo "!! do NOT wipe the pod yet. Fix this and run pull.sh again."; exit 1; }
rsync -az --exclude '*.tmp.mp4' --exclude '.running' --exclude 'musetalk_results/' -e "$SSH" "$HOST:p3t/out/" "$DEST/" \
  || fail "the results did not copy"
rsync -az -e "$SSH" "$HOST:p3t/logs/run.log" "$DEST/run-$(date +%Y%m%d-%H%M).log" || true
sums="$($SSH "$HOST" "cd p3t/out && find . -type f -size +0c ! -name '*.tmp.mp4' ! -name '.running' ! -path '*musetalk_results*' -exec sha256sum {} +")" \
  || fail "could not list the results on the pod"
if [ -n "$sums" ]; then
  bad="$(cd "$DEST" && printf '%s\n' "$sums" | shasum -a 256 -c - 2>/dev/null | grep -v ': OK$' || true)"
  [ -z "$bad" ] || { printf '%s\n' "$bad"; fail "these results did not reach this Mac"; }
fi
running="$($SSH "$HOST" '[ -e p3t/out/.running ] && echo yes || echo no')"
echo "here: $(find "$DEST" -name 'AIGEN_*_raw.mp4' | wc -l | tr -d ' ') clips, $(du -sh "$DEST" | cut -f1)"
if [ "$running" = yes ]; then
  echo "a step is still running on the pod (tail ~/p3t/logs/run.log): pull again when it ends."
else
  echo "everything on the pod is here and the checksums match."
  echo "next on the Mac: ../.venv/bin/python -m talk.lipsync project --ae pca_k128,conv_k128"
  echo "wipe when no step is left: ssh -p $PORT $HOST 'bash ~/p3t/code/talk/pod/wipe.sh'"
fi
