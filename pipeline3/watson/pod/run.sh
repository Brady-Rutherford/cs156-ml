#!/usr/bin/env bash
# On the POD, after setup.sh: the Watson-GPT chain, step by step. Logs to ~/p3w.log.
#   tmux new -s p3w                       (detach: Ctrl-b then d; back: tmux attach -t p3w)
#   bash ~/p3w/watson/pod/run.sh          # STEPS="smoke trainA trainB score generate" by default
#   STEPS="trainA" MINUTES=300 bash ~/p3w/watson/pod/run.sh
#   CUDA_VISIBLE_DEVICES=1 bash ~/p3w/watson/pod/run.sh      # a second GPU, if the pod has one
#
# Steps (each job skips what it finished before and continues what it started, so rerunning the
# same command after any stop goes on from there):
#   smoke     4 SFT + 3 DPO steps, 64 answers, then 32 rows per set scored (with the Pipeline 2
#             check) and sampled. Prints the full-run estimate for this GPU. ~20-30 min.
#   smokeB    (not in the default list) the same few steps for variant B, to time its larger SFT
#   trainA    Watson-GPT with Brady-GPT's recipe, variant A (his turns x3): SFT, SPIN answers,
#             checks, DPO, merge, checks, recipe check -> run `watson`
#   trainB    the same with variant B, the mixture Brady-GPT as trained had (his turns x3 plus the
#             classmates' turns x1 under their own tag; voice check after SFT) -> run `watsonB`.
#             CLASSMATES_VAL=none validates on his turns only (faster; not Brady-GPT's rule)
#   score     every model's loss on every real test answer -> ~/p3w/out/watson/scores.parquet.
#             Variant A's models always; variant B's, and the classmate-tag (voice) cells, once
#             trainB has finished. Rerun after trainB: only what is missing gets scored.
#   generate  one answer per test row from Brady-GPT (B and A) and Watson-GPT (A, and B once
#             trained) -> ~/p3w/out/watson/generations/
#   debate    (not in the default list) Brady-GPT and Watson-GPT debate an invented class
#             (watson/debate/wizards.toml; DEBATE_CONFIG= for another): 12 ranked candidates per
#             pairing (Brady-GPT as trained vs Watson-GPT A, vs Watson-GPT B once trained, and the
#             pretrained model in both seats) -> ~/p3w/out/debate/. One 7B model with every adapter
#             beside it: about 18 GB of GPU memory. INTERRUPTS=file.json runs the second pass.
#   segments  (not in the default list) the playlist: one debate over DEBATE_CONFIGS in order
#             (default: ~/p3w/debate_configs/*.toml, sorted), out/debate/$DEBATE_NAME/ (default
#             "segments"). DEBATE_N= candidates (default: the first config's `debates`), DEBATE_CARRY=0
#             for fresh starts, DEBATE_PAIRINGS= (default auto), STITCH=seedA,seedB,seedC for one
#             stitched debate, INTERRUPTS= for the second pass, DEBATE_EXTRA="--turn-mode natural
#             --engage ask --pick engage" (or set those keys in the first config) for the turn mode.
#   pilot     (not in the default list) the turn-taking pilot: arms PILOT_ARMS (default A,B,C,D,E,F)
#             on the first two of DEBATE_CONFIGS (PILOT_CONFIGS to change), PILOT_SEEDS seeds
#             (default 3), pairing brady_b:watson, 3 exchanges per segment -> out/debate/pilot/
#             with pilot_table.md and every transcript.
# A job that hits MINUTES (default 480) stops cleanly and the chain stops with it: run again.
#
# Sharing the GPU: every GPU job holds a lock file (GPU_LOCK, default ~/.gpu-<CUDA_VISIBLE_DEVICES>.lock,
# i.e. ~/.gpu-all.lock when unset) while it runs, and waits for it otherwise. Another job on this pod
# that takes the same lock with `flock` never overlaps with these. LOCK=0 skips the lock and runs
# beside whatever holds the card: only for a job that fits in the memory left (the debate, ~18 GB).
set -uo pipefail
W="${P3W:-$HOME/p3w}"
PY="$W/env/.venv/bin/python"
LOG="${LOG:-$HOME/p3w.log}"
STEPS="${STEPS:-smoke trainA trainB score generate}"
CLASSMATES_VAL="${CLASSMATES_VAL:-keep}"
MINUTES="${MINUTES:-480}"
LOCKFILE="${GPU_LOCK:-$HOME/.gpu-${CUDA_VISIBLE_DEVICES:-all}.lock}"
DEBATE_CONFIG="${DEBATE_CONFIG:-$W/watson/debate/wizards.toml}"
DEBATE_CONFIGS="${DEBATE_CONFIGS:-$(ls "$W"/debate_configs/*.toml 2>/dev/null | sort | tr '\n' ' ')}"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN 2>/dev/null || true
cd "$W" || exit 1
[ -x "$PY" ] || { echo "!! no $PY: run setup.sh first"; exit 1; }
step() { echo "== $(date +%H:%M:%S) $*" | tee -a "$LOG"; }
: > "$W/RUNNING"
trap 'rm -f "$W/RUNNING"' EXIT

job() {  # label, python module, args...: 0 = finished, 3 = stopped at the time limit, else failed
  local label=$1; shift
  if [ "${LOCK:-1}" = 0 ]; then
    step "$label (no GPU lock: sharing the card)"
    "$PY" -m "$@" --root "$W" 2>&1 | tee -a "$LOG"
  else
    step "$label (GPU lock $LOCKFILE)"
    flock "$LOCKFILE" "$PY" -m "$@" --root "$W" 2>&1 | tee -a "$LOG"
  fi
  local code=${PIPESTATUS[0]}
  case $code in
    0) return 0 ;;
    3) step "$label stopped at its time limit; run the same command again to continue"; exit 3 ;;
    *) step "$label FAILED (exit $code). Fix it and run again: finished work is kept."; exit "$code" ;;
  esac
}

estimate() {  # the smoke run's full-run estimate, numbers only
  "$PY" - "$W" <<'EOF' | tee -a "$LOG"
import json, sys
from pathlib import Path
w = Path(sys.argv[1])
s = json.loads((w / "runs/smoke/summary.json").read_text())
print("full-run estimate on this GPU, minutes of training (plus model loading):", s.get("estimate_full_run_minutes"))
for k in ("sft", "spin", "dpo"):
    d = s.get(k) or {}
    print(f"  {k}: peak GPU memory {d.get('peak_gb')} GB of {d.get('gpu_gb')} ({d.get('gpu')})")
m = json.loads((w / "out/smoke/scores_meta.json").read_text())
for k, v in m.get("models", {}).items():
    c = v.get("pipeline2_check")
    print(f"  score {k}: {v.get('items_per_second')} answers/s" + (f"; against Pipeline 2: mean |diff| {c['mean_abs_diff']:.4f}, passed {c['passed']}" if c else ""))
EOF
}

for s in $STEPS; do
  case $s in
    smoke)
      job "smoke: train (variant A)" watson.wgtrain --run smoke --smoke --minutes 60
      job "smoke: score" watson.wgscore --run smoke --smoke --minutes 30
      job "smoke: generate" watson.wgsample --run smoke --smoke --minutes 30
      estimate ;;
    smokeB)
      job "smoke: train (variant B)" watson.wgtrain --run smokeB --variant B --smoke --minutes 60 ;;
    trainA)   job "train Watson-GPT, variant A" watson.wgtrain --run watson --minutes "$MINUTES" ;;
    trainB)   job "train Watson-GPT, variant B" watson.wgtrain --run watsonB --variant B \
                --classmates-val "$CLASSMATES_VAL" --minutes "$MINUTES" ;;
    score)
      models="brady_b,base,watson,brady_a,watson_sft"; extra=()
      if [ -f runs/watsonB/done/sft.json ]; then models="$models,watson_b_sft,brady_sft_b,brady_sft_a"; extra=(--voice); fi
      if [ -f runs/watsonB/done/dpo.json ]; then models="$models,watson_b"; fi
      job "score ($models)" watson.wgscore --run watson --run-b watsonB --models "$models" "${extra[@]}" --minutes "$MINUTES" ;;
    generate)
      models="brady_b,watson,brady_a"
      if [ -f runs/watsonB/done/dpo.json ]; then models="$models,watson_b"; fi
      job "generate ($models)" watson.wgsample --run watson --run-b watsonB --models "$models" --minutes "$MINUTES" ;;
    debate)
      job "debate" watson.wgdebate --config "$DEBATE_CONFIG" --run watson --run-b watsonB \
        ${INTERRUPTS:+--interrupts "$INTERRUPTS"} --minutes "$MINUTES" ;;
    segments)
      [ -n "$DEBATE_CONFIGS" ] || { step "segments: no configs (scp them to $W/debate_configs/ or set DEBATE_CONFIGS)"; exit 2; }
      carry=--carry; [ "${DEBATE_CARRY:-1}" = 0 ] && carry=--no-carry
      # shellcheck disable=SC2086
      job "debate segments" watson.wgdebate --configs $DEBATE_CONFIGS --name "${DEBATE_NAME:-segments}" "$carry" \
        --pairings "${DEBATE_PAIRINGS:-auto}" --run watson --run-b watsonB ${DEBATE_N:+--debates "$DEBATE_N"} \
        ${STITCH:+--stitch "$STITCH"} ${INTERRUPTS:+--interrupts "$INTERRUPTS"} ${DEBATE_EXTRA:-} --minutes "$MINUTES" ;;
    pilot)
      pc="${PILOT_CONFIGS:-$(echo $DEBATE_CONFIGS | cut -d' ' -f1-2)}"
      [ -n "$pc" ] || { step "pilot: no configs (scp them to $W/debate_configs/ or set PILOT_CONFIGS)"; exit 2; }
      # shellcheck disable=SC2086
      job "pilot (arms ${PILOT_ARMS:-A,B,C,D,E,F})" watson.wgdebate --configs $pc --name "${PILOT_NAME:-pilot}" \
        --pairings brady_b:watson --run watson --run-b watsonB --pilot "${PILOT_ARMS:-A,B,C,D,E,F}" \
        --pilot-seeds "${PILOT_SEEDS:-3}" --pilot-segment-words "${PILOT_SEGMENT_WORDS:-0}" --minutes "$MINUTES" ;;
    *) step "unknown step '$s' (known: smoke smokeB trainA trainB score generate debate segments pilot)"; exit 2 ;;
  esac
done
step "steps done: $STEPS. On the Mac: bash pipeline3/watson/pod/pull.sh HOST PORT"
