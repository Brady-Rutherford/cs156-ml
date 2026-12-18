#!/usr/bin/env bash
# On the POD: fine-tune VoxCPM2 on one person's voice (official LoRA recipe), with the accent,
# similarity, WER and whisper checks on chosen checkpoints. Logs to ~/p3v/logs/ft.log.
#   Watson (same recipe as Brady's r1; his defaults: a checkpoint every 50 steps, validation every
#   150, stop at 750, a 70-minute training budget):
#   PERSON=watson GPU=0 bash ~/p3v/code/voices/pod/ft.sh prepare
#   PERSON=watson GPU=0 bash ~/p3v/code/voices/pod/ft.sh loop
#   tmux new -s ft
#   PERSON=brady RUN=r1 GPU=0 bash ~/p3v/code/voices/pod/ft.sh prepare     # manifests + config
#   PERSON=brady RUN=r1 GPU=0 MINUTES=45 bash ~/p3v/code/voices/pod/ft.sh loop
#   PERSON=brady RUN=r1 bash ~/p3v/code/voices/pod/ft.sh status            # the results table so far
#
# loop: train in chunks of CHUNK_MIN minutes (the trainer is stopped with SIGINT, which makes it save
# a checkpoint; the next chunk resumes from it), and after each chunk synthesise the accent set
# (5 held-out sentences + Brady's 3 vowel sentences or Watson's 3 "hey man" lines) for each new
# evaluated checkpoint (FT_EVAL_STEPS; default Brady: all, Watson: 0,300,450,550,650,750) with each
# reference in FT_REF (default Brady: accent+long, Watson: heyman,long), and run the checks.
# It stops when MINUTES of training are used up (counted across runs: start it again to continue
# "until it sounds good"), when step STOP_AT exists, or when STEPS are done. Checkpoints come
# every CKPT_STEPS steps, validation every VALID_STEPS (default CKPT_STEPS).
# results: ~/p3v/runs/ft/$PERSON/$RUN/results.csv (one row per checkpoint: losses, accent
# retention and group posteriors, similarity, WER, flags, a suggested checkpoint); audio:
# ~/p3v/out/voxcpm2-ft-$RUN-sNNNNNN/accent/. Flags never delete anything.
# Console and ~/p3v/logs/ft.log leave out the trainer's lines that quote sample text; the full
# stream is in ~/p3v/logs/ft.full.log (stays on the pod).
# Settings: STEPS (1500), CKPT_STEPS (150), CHUNK_MIN (10), MINUTES (45), LR (1e-4), RANK (32),
# NO_EXTRA=1 (leave the quiet-room recording out of training), MAX_GPU_GB (32; LoRA needs ~20),
# FT_REF (accent+long: the reference for the checkpoints' sentences; the newest also gets the default),
# LOCK=0 (no shared-card lock). Hub offline throughout (env.sh).
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
STEP="${1:-status}"
PERSON="${PERSON:-brady}"; RUN="${RUN:-r1}"
# Watson: Brady's r1 recipe with a checkpoint every 50 steps (validation every 150), to step 750
if [ "$PERSON" = watson ]; then D_CKPT=50; D_VALID=150; D_STOP=750; D_MIN=70; else D_CKPT=150; D_VALID=""; D_STOP=""; D_MIN=45; fi
STEPS="${STEPS:-1500}"; CKPT_STEPS="${CKPT_STEPS:-$D_CKPT}"; CHUNK_MIN="${CHUNK_MIN:-10}"; MINUTES="${MINUTES:-$D_MIN}"
LR="${LR:-1e-4}"; RANK="${RANK:-32}"; MAX_GPU_GB="${MAX_GPU_GB:-32}"
VX="$P3V/envs/voxcpm/bin/python"; EV="$P3V/envs/eval/bin/python"; AC="$P3V/envs/accent/bin/python"
case "$PERSON" in
  brady)  FT_REF="${FT_REF:-accent+long}"; FT_EVAL_STEPS="${FT_EVAL_STEPS:-}"
          PFX="voxcpm2-ft-$RUN-"; SFX="_ft_$RUN" ;;
  watson) FT_REF="${FT_REF:-heyman,long}"; FT_EVAL_STEPS="${FT_EVAL_STEPS:-0,300,450,550,650,750}"
          PFX="voxcpm2-ft-$PERSON-$RUN-"; SFX="_ft_${PERSON}_$RUN" ;;
  *) echo "unknown PERSON $PERSON"; exit 2 ;;
esac
D_VALID="${D_VALID:-$CKPT_STEPS}"; VALID_STEPS="${VALID_STEPS:-$D_VALID}"; STOP_AT="${STOP_AT-$D_STOP}"
RD="$P3V/runs/ft/$PERSON/$RUN"
LOCKFILE="$HOME/.gpu-$CUDA_VISIBLE_DEVICES.lock"
locked() { if [ "${LOCK:-1}" != 0 ]; then flock "$LOCKFILE" "$@"; else "$@"; fi; }
# a time limit that stops the trainer with SIGINT (it saves a checkpoint); without `timeout`
# (not on macOS: tests only) the trainer runs to its own end
limit_for() { LIMIT=(); if command -v timeout >/dev/null; then LIMIT=(timeout -s INT -k 300 "${1}m"); fi; }
# the trainer prints the first words of its validation samples' text: they go only to the full log
# on the pod (ft.full.log), never to the console or ft.log
quiet() { grep --line-buffered -v -E 'with text:|[Tt]ext: ' || true; }
ft() { "$VX" -m voices.ft "$@" --root "$P3V" --person "$PERSON" --run "$RUN"; }
step() { echo; echo "== $(date +%H:%M:%S) $*"; }
cd "$P3V/code"

show() {
  "$VX" -m voices.ft table --root "$P3V" --person "$PERSON" --run "$RUN" --variant "$FT_REF" \
    ${FT_EVAL_STEPS:+--eval-steps "$FT_EVAL_STEPS"} > /dev/null
  if [ -f "$RD/results.csv" ]; then column -s, -t < "$RD/results.csv" | cut -c1-240; else echo "no checkpoint evaluated yet"; fi
}

need_accent_refs() {                    # the accent-picked reference needs the accent check's per-clip scores
  if [[ ",$FT_REF," == *",accent"* ]] && [ ! -f "$P3V/out/checks/accent_refs.json" ]; then
    step "accent check on the real clips first (for the $FT_REF reference)"
    locked "$AC" -m voices.checks accent --root "$P3V" --prefix "real-only-" --suffix "_real" ${CHECKS_FAKE:+--fake}
  fi
}

evaluate() {
  need_accent_refs
  step "synthesise the listening set for new evaluated checkpoints (references $FT_REF)"
  locked "$VX" -m voices.ft synth --root "$P3V" --person "$PERSON" --run "$RUN" --variant "$FT_REF" \
    ${FT_EVAL_STEPS:+--eval-steps "$FT_EVAL_STEPS"} ${FT_FAKE:+--fake}
  if [ -f "$RD/.synth_new" ]; then        # the checks only after a round that made new audio
    step "accent check (fine-tuned checkpoints)"
    locked "$AC" -m voices.checks accent --root "$P3V" --prefix "$PFX" --suffix "$SFX" ${CHECKS_FAKE:+--fake}
    step "similarity and WER (fine-tuned checkpoints)"
    locked "$EV" -m voices.checks score --root "$P3V" --prefix "$PFX" --suffix "$SFX" --tasks accent ${CHECKS_FAKE:+--fake}
    rm -f "$RD/.synth_new"
  fi
  show
}

{
  case "$STEP" in
    prepare)
      if [ -f "$P3V/data/clips/extra_index.jsonl" ] && grep -q '"text": ""' "$P3V/data/clips/extra_index.jsonl"; then
        step "transcribing the extra recordings first"
        locked "$EV" -m voices.checks transcribe-extra --root "$P3V" ${CHECKS_FAKE:+--fake}
      fi
      step "prepare $PERSON/$RUN: $STEPS steps, a checkpoint every $CKPT_STEPS, validation every $VALID_STEPS"
      ft prepare --steps "$STEPS" --ckpt-steps "$CKPT_STEPS" --valid-steps "$VALID_STEPS" --lr "$LR" --rank "$RANK" \
        ${NO_EXTRA:+--no-extra}
      ;;
    train)
      step "train for $CHUNK_MIN min"
      limit_for "$CHUNK_MIN"
      locked "${LIMIT[@]+"${LIMIT[@]}"}" "$VX" -m voices.ft train --root "$P3V" --person "$PERSON" --run "$RUN" --max-gpu-gb "$MAX_GPU_GB" || true
      ;;
    eval) evaluate ;;
    table|status) show ;;
    loop)
      [ -f "$RD/config.yaml" ] || { echo "!! run prepare first"; exit 1; }
      used="$(cat "$RD/minutes_used" 2>/dev/null || echo 0)"
      while :; do
        last="$( (ls -d "$RD"/ckpt/step_* 2>/dev/null || true) | sed 's/.*step_//' | sort -n | tail -1)"
        last=$((10#${last:-0}))
        if [ "$last" -ge $((STEPS - 1)) ]; then step "all $STEPS steps done"; break; fi
        if [ -n "$STOP_AT" ] && [ "$last" -ge "$STOP_AT" ]; then step "step $STOP_AT reached"; break; fi
        if [ "$used" -ge "$MINUTES" ]; then step "$used of $MINUTES training minutes used: stopping (run loop again with a larger MINUTES to go on)"; break; fi
        chunk=$(( MINUTES - used < CHUNK_MIN ? MINUTES - used : CHUNK_MIN ))
        step "train $chunk min (used $used of $MINUTES), from step $last"
        t0=$(date +%s)
        limit_for "$chunk"
        locked "${LIMIT[@]+"${LIMIT[@]}"}" "$VX" -m voices.ft train --root "$P3V" --person "$PERSON" --run "$RUN" --max-gpu-gb "$MAX_GPU_GB" || true
        used=$(( used + ($(date +%s) - t0 + 59) / 60 ))
        echo "$used" > "$RD/minutes_used"
        evaluate
      done
      ;;
    *) echo "unknown step $STEP (prepare | loop | train | eval | status)"; exit 2 ;;
  esac
} 2>&1 | tee -a "$P3V/logs/ft.full.log" | quiet | tee -a "$P3V/logs/ft.log"
