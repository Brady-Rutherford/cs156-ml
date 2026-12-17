#!/usr/bin/env bash
# On the MAC: bring Watson-GPT's results back from the pod, and say whether they all arrived.
#   bash ~/cs156-ml/pipeline3/watson/pod/pull.sh user@HOST [PORT] [SSH_KEY]
#   ADAPTERS=1 bash ...pull.sh ...       # also Watson-GPT's LoRA adapters (160 MB each; private)
#
# Into pipeline3/private/runs/watson/ (git-ignored), mirroring ~/p3w:
#   out/<run>/      scores.parquet, scores_meta.json, inputs.json, generations/ (class-derived text)
#   runs/<run>/     summary.json, log.txt, done/*.json, sft/ and dpo/ log_history.json (numbers)
#   logs/           the pod's ~/p3w.log
# Never pulled: merged models (15 GB each), trainer checkpoints, the SPIN and check answers, the
# per-model score files (scores.parquet has them all). Every file pulled must match the pod's copy by
# sha256 before wipe.sh.
set -euo pipefail
HOST="${1:?usage: pull.sh user@host [port] [ssh_key]}"
PORT="${2:-22}"
KEY="${3:-}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new${KEY:+ -i $KEY}"
P3="$(cd "$(dirname "$0")/../.." && pwd)"
DEST="${DEST:-$P3/private/runs/watson}"
mkdir -p "$DEST/out" "$DEST/runs" "$DEST/logs"
fail() { echo "!! $*"; echo "!! do NOT wipe the pod yet. Fix this and run pull.sh again."; exit 1; }

OUT_FILTER=(--exclude '*.partial' --exclude '*.tmp' --exclude 'scores/')
RUN_FILTER=(--exclude 'checkpoint-*/' --exclude 'merged/' --exclude 'spin/' --exclude 'checks/' --exclude 'data_B/'
            --include '*/' --include 'summary.json' --include 'log.txt' --include 'done/*.json' --include 'log_history.json')
[ -n "${ADAPTERS:-}" ] && RUN_FILTER+=(--include 'sft/adapter_*' --include 'dpo/adapter_*')
RUN_FILTER+=(--exclude '*')

rsync -az "${OUT_FILTER[@]}" -e "$SSH" "$HOST:p3w/out/" "$DEST/out/" || fail "the results did not copy"
rsync -az --prune-empty-dirs "${RUN_FILTER[@]}" -e "$SSH" "$HOST:p3w/runs/" "$DEST/runs/" || fail "the run summaries did not copy"
rsync -az -e "$SSH" "$HOST:p3w.log" "$DEST/logs/pod-$(date +%Y%m%d-%H%M).log" || true

# The same files, listed on the pod, checked here by sha256 (a file of the same name could be left
# from an earlier pull).
sums="$($SSH "$HOST" "cd p3w && { find out -type f -size +0c ! -name '*.partial' ! -name '*.tmp' ! -path '*/scores/*'; \
  find runs -type f -size +0c ! -path '*/checkpoint-*' ! -path '*/merged/*' ! -path '*/spin/*' ! -path '*/checks/*' ! -path '*/data_B/*' \
  \\( -name summary.json -o -name log.txt -o -path '*/done/*.json' -o -name log_history.json \
  ${ADAPTERS:+-o -path '*/sft/adapter_*' -o -path '*/dpo/adapter_*'} \\); } | xargs -r sha256sum")" \
  || fail "could not list the results on the pod"
if [ -n "$sums" ]; then
  bad="$(cd "$DEST" && printf '%s\n' "$sums" | shasum -a 256 -c - 2>/dev/null | grep -v ': OK$' || true)"
  [ -z "$bad" ] || { printf '%s\n' "$bad"; fail "these results did not reach this Mac"; }
fi
running="$($SSH "$HOST" '[ -e p3w/RUNNING ] && echo yes || echo no')"
echo "here: $(printf '%s\n' "$sums" | grep -c . || true) files, checksums match; $(du -sh "$DEST" | cut -f1) in $DEST"
if [ "$running" = yes ]; then
  echo "run.sh is still running on the pod (or was killed part way): pull again when it ends."
else
  echo "run.sh is not running. Analysis: cd pipeline3 && ../.venv/bin/python -m watson.analyze --run watson"
  echo "Wipe (bash ~/p3w/watson/pod/wipe.sh), then terminate the pod, only when no step is left to run."
fi
