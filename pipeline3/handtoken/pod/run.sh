#!/usr/bin/env bash
# On the POD: the hand-token run.
#   bash ~/p3/handtoken/pod/run.sh check    six real steps on the real classes: speed and memory
#   bash ~/p3/handtoken/pod/run.sh train    the fold-0 run (settings fixed in PREREG.md), then scores
#   bash ~/p3/handtoken/pod/run.sh score    scores only (validation and test) from the best checkpoint
#   bash ~/p3/handtoken/pod/run.sh probe    the frozen model with only the hand row trained, then scores
# A rerun continues where it stopped. BATCH and ACCUM change memory use, not the effective batch
# of 8 (BATCH=4 ACCUM=2 on a 96 GB card if the check shows room). RUN names the output folder.
# Logs to ~/p3.log; ~/p3/runs/<run>/log.jsonl has one line per step and per evaluation.
# Sharing the card: every GPU job here holds the same lock file as the Watson-GPT scripts
# (GPU_LOCK, default ~/.gpu-<CUDA_VISIBLE_DEVICES>.lock), so the two never overlap on one GPU.
set -euo pipefail
STAGE="${1:?usage: run.sh check|train|score|probe}"
P3="$HOME/p3"; PY="$P3/venv/bin/python"; LOG="$HOME/p3.log"
BATCH="${BATCH:-2}"; ACCUM="${ACCUM:-4}"; MINUTES="${MINUTES:-300}"
REV="${HT_REV-a81bae42db3975be1671e27b9c9a56da1a9f980f}"
LOCK="${GPU_LOCK:-$HOME/.gpu-${CUDA_VISIBLE_DEVICES:-all}.lock}"
gpu() { if command -v flock >/dev/null 2>&1; then flock "$LOCK" "$@"; else "$@"; fi; }
# HT_BASE (another base model or a local folder) and EXTRA (more train options) are for tests.
BASE_ARGS=(); [ -n "${HT_BASE:-}" ] && BASE_ARGS=(--base "$HT_BASE")
[ -n "$REV" ] && BASE_ARGS+=(--revision "$REV")
read -r -a EXTRA_ARGS <<< "${EXTRA:-}"
export PYTHONPATH="$P3" TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
step() { echo "== $(date +%H:%M:%S) $*" | tee -a "$LOG"; }
cd "$P3"
RUNNING="$P3/runs/$STAGE.running"; mkdir -p "$P3/runs"; : > "$RUNNING"
trap 'code=$?; [ "$code" -eq 0 ] || step "$STAGE FAILED (exit $code). Fix it and run again: finished work is kept."' EXIT
scores() {  # $1 run name
  for part in val test; do
    [ -f "$P3/runs/$1/scores_$part.parquet" ] && { step "$1: $part scores exist, skipped"; continue; }
    step "$1: scoring the $part classes"
    gpu "$PY" -m handtoken.score --data "$P3/data" --run "$P3/runs/$1" --classes "$part" --batch 4 2>&1 | tee -a "$LOG"
  done
}
case "$STAGE" in
  check)
    step "check: six steps (batch $BATCH x $ACCUM)"
    rm -rf "$P3/runs/check6"
    gpu "$PY" -m handtoken.train --data "$P3/data" --out "$P3/runs/check6" "${BASE_ARGS[@]}" --batch "$BATCH" --accum "$ACCUM" \
      --max-steps 6 --eval-every 3 --val-classes 2 --log-every 1 "${EXTRA_ARGS[@]}" 2>&1 | tee -a "$LOG" ;;
  train)
    RUN="${RUN:-fold0}"
    step "train $RUN (batch $BATCH x $ACCUM, time limit $MINUTES min)"
    gpu "$PY" -m handtoken.train --data "$P3/data" --out "$P3/runs/$RUN" "${BASE_ARGS[@]}" --batch "$BATCH" --accum "$ACCUM" \
      --max-minutes "$MINUTES" "${EXTRA_ARGS[@]}" 2>&1 | tee -a "$LOG"
    scores "$RUN" ;;
  score) scores "${RUN:-fold0}" ;;
  probe)
    RUN="${RUN:-fold0_frozen}"
    step "probe $RUN: frozen model, hand row only"
    gpu "$PY" -m handtoken.train --data "$P3/data" --out "$P3/runs/$RUN" "${BASE_ARGS[@]}" --lora-r 0 --lam-lm 0 --no-grad-ckpt \
      --batch 4 --accum 2 --epochs 1 --max-minutes "$MINUTES" "${EXTRA_ARGS[@]}" 2>&1 | tee -a "$LOG"
    scores "$RUN" ;;
  *) echo "usage: run.sh check|train|score|probe"; exit 2 ;;
esac
rm -f "$RUNNING"
step "$STAGE done"
