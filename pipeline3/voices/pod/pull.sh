#!/usr/bin/env bash
# On the MAC: bring the pod's results back and check that they all arrived.
#   bash pipeline3/voices/pod/pull.sh user@HOST PORT [SSH_KEY]
# Into pipeline3/private/voices/pod/ (git-ignored): out/ (generated AIGEN_*.wav files, manifests,
# run.json files, checks/summary.json and scores, the environments' package lists) and the log.
# Every finished file on the pod must match this Mac's copy by checksum before wipe.sh.
set -euo pipefail
HOST="${1:?usage: pull.sh user@host [port] [ssh_key]}"
PORT="${2:-22}"
KEY="${3:-}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new${KEY:+ -i $KEY}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
DEST="$HERE/../private/voices/pod"
mkdir -p "$DEST/out" "$DEST/logs"
fail() { echo "!! $*"; echo "!! do NOT wipe the pod yet. Fix this and run pull.sh again."; exit 1; }

rsync -az --exclude '*.part' --exclude '.running' -e "$SSH" "$HOST:p3v/out/" "$DEST/out/" || fail "the results did not copy"
rsync -az -e "$SSH" "$HOST:p3v/logs/run.log" "$DEST/logs/run-$(date +%Y%m%d-%H%M).log" || true
rsync -az -e "$SSH" "$HOST:p3v/logs/ft.log" "$DEST/logs/ft-$(date +%Y%m%d-%H%M).log" 2>/dev/null || true
# fine-tuning: results tables, configs, logs (not the checkpoints: weights stay on the pod unless FT_WEIGHTS=1)
mkdir -p "$DEST/runs"
rsync -az --include '*/' --include 'results.*' --include 'prepared.json' --include 'config.yaml' --include 'minutes_used' \
  --include 'sources.jsonl' --exclude '*' -e "$SSH" "$HOST:p3v/runs/" "$DEST/runs/" 2>/dev/null || true
# FT_WEIGHTS="watson/r1/step_0000650 brady/r2/step_0000650": those LoRA checkpoints (weights + config
# only), into private/voices/pod/runs/ft/<person>/<run>/ckpt/<step>/ (push.sh WHAT=ckpt sends them back).
# The older form run/step (no person) means Brady.
for w in ${FT_WEIGHTS:-}; do
  case "$w" in */*/*) person="${w%%/*}"; rest="${w#*/}";; *) person=brady; rest="$w";; esac
  run="${rest%%/*}"; stp="${rest#*/}"
  mkdir -p "$DEST/runs/ft/$person/$run/ckpt/$stp"
  rsync -az --include 'lora_weights.*' --include 'lora_config.json' --exclude '*' -e "$SSH" \
    "$HOST:p3v/runs/ft/$person/$run/ckpt/$stp/" "$DEST/runs/ft/$person/$run/ckpt/$stp/" \
    && echo "weights: $person $run $stp" || fail "could not copy the $person $run $stp weights"
done

sums="$($SSH "$HOST" "cd p3v/out && find . -type f -size +0c ! -name '*.part' ! -name '.running' -exec sha256sum {} +")" \
  || fail "could not list the results on the pod"
if [ -n "$sums" ]; then
  bad="$(cd "$DEST/out" && printf '%s\n' "$sums" | shasum -a 256 -c - 2>/dev/null | grep -v ': OK$' || true)"
  [ -z "$bad" ] || { printf '%s\n' "$bad"; fail "these results did not reach this Mac"; }
fi
running="$($SSH "$HOST" '[ -e p3v/out/.running ] && echo yes || echo no')"
echo "here: $(find "$DEST/out" -name 'AIGEN_*.wav' | wc -l | tr -d ' ') generated files, $(du -sh "$DEST" | cut -f1)"
[ -f "$DEST/out/checks/summary.json" ] && echo "scores: $DEST/out/checks/summary.json"
if [ "$running" = yes ]; then
  echo "a step is still running on the pod (tail ~/p3v/logs/run.log): pull again when it ends."
else
  echo "everything on the pod is here and the checksums match."
  echo "Wipe when no step is left to run: ssh -p $PORT $HOST 'bash ~/p3v/code/voices/pod/wipe.sh'"
fi
