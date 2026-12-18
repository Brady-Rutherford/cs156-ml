#!/usr/bin/env bash
# On the MAC: bring the weights, logs and evaluation back, and check every file by sha256.
#   bash pipeline3/faces/ae/pod/pull.sh user@HOST [PORT] [SSH_KEY]
# Into pipeline3/private/faces/ae_out/ (git-ignored; the figures show faces):
#   runs/<model>_k<k>/   best.pt, log.jsonl, done.json   (pca/: pca.pt)   about 330 MB
#   eval/                tables (CSV/JSON) and figures
#   pod-<date>.log       the pod's ~/p3a.log
# Never pulled: last.pt of an unfinished run (the pod keeps it to continue), the check runs.
set -euo pipefail
HOST="${1:?usage: pull.sh user@host [port] [ssh_key]}"
PORT="${2:-22}"
KEY="${3:-}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new${KEY:+ -i $KEY}"
P3="$(cd "$(dirname "$0")/../../.." && pwd)"
DEST="${DEST:-$P3/private/faces/ae_out}"
mkdir -p "$DEST/runs" "$DEST/eval"
fail() { echo "!! $*"; echo "!! do NOT wipe the pod yet. Fix this and run pull.sh again."; exit 1; }
for r in runs runs_stage runs_stage48; do
  $SSH "$HOST" "[ -d p3a/$r ]" || continue
  mkdir -p "$DEST/$r"
  rsync -az --include '*/' --include 'best.pt' --include 'pca.pt' --include 'log.jsonl' --include 'done.json' \
    --exclude '*' -e "$SSH" "$HOST:p3a/$r/" "$DEST/$r/" || fail "$r did not copy"
done
if $SSH "$HOST" "[ -d p3a/latent_runs ]"; then      # small weights only: PCA, k = 128, the decoder blocks
  mkdir -p "$DEST/latent_runs"
  rsync -az --include '*/' --include 'lpca_*.npz' --include 'log.jsonl' --include 'done.json' \
    --include '*_k128/best.pt' --include 'lae.pt' --include 'decoder_last.pt' --exclude '*' \
    -e "$SSH" "$HOST:p3a/latent_runs/" "$DEST/latent_runs/" || fail "latent_runs did not copy"
fi
for e in eval eval_stage eval_stage48 latent_eval; do
  $SSH "$HOST" "[ -d p3a/$e ]" || continue
  mkdir -p "$DEST/$e"
  rsync -az -e "$SSH" "$HOST:p3a/$e/" "$DEST/$e/" || fail "$e did not copy"
done
rsync -az -e "$SSH" "$HOST:p3a.log" "$DEST/pod-$(date +%Y%m%d-%H%M).log" || true
sums="$($SSH "$HOST" "cd p3a && { find runs runs_stage runs_stage48 -type f \\( -name best.pt -o -name pca.pt -o -name log.jsonl -o -name done.json \\) 2>/dev/null; \
  find latent_runs -type f \\( -name 'lpca_*.npz' -o -name log.jsonl -o -name done.json -o -path '*_k128/best.pt' -o -name lae.pt -o -name decoder_last.pt \\) 2>/dev/null; \
  find eval eval_stage eval_stage48 latent_eval -type f 2>/dev/null; } | sort | xargs -r sha256sum")" || fail "could not list the results on the pod"
if [ -n "$sums" ]; then
  bad="$(cd "$DEST" && printf '%s\n' "$sums" | shasum -a 256 -c - 2>/dev/null | grep -v ': OK$' || true)"
  [ -z "$bad" ] || { printf '%s\n' "$bad"; fail "these files did not reach this Mac whole"; }
fi
done_runs="$(find "$DEST/runs" -name done.json | wc -l | tr -d ' ')"
running="$($SSH "$HOST" '[ -e p3a/RUNNING ] && echo yes || echo no')"
echo "here: $(printf '%s\n' "$sums" | grep -c . || true) files, checksums match; $done_runs finished runs; $(du -sh "$DEST/runs" | cut -f1) of runs"
if [ "$running" = yes ]; then
  echo "run.sh is still running on the pod (or was killed part way): pull again when it ends."
else
  echo "run.sh is not running. Wipe with: bash ~/p3a/code/faces/ae/pod/wipe.sh (when nothing is left to run)"
fi
