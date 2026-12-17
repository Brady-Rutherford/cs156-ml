#!/usr/bin/env bash
# On the POD: rung 2's pretrained steps (talk/pod/lipsync_run.py). Logs to ~/p3t/logs/run.log.
#   tmux new -s talk         (detach: Ctrl-b d; back: tmux attach -t talk)
#   GPU=0 bash ~/p3t/code/talk/pod/run.sh check
#   GPU=0 WAVS=smoke bash ~/p3t/code/talk/pod/run.sh smoke        # one LatentSync item, ~2-4 min
#   GPU=0 WAVS=smoke bash ~/p3t/code/talk/pod/run.sh all          # every input x every WAV
#   WAVS=debate WAVS_FROM=DIR BRADY_SRC=video_... WATSON_SRC=video_... bash .../run.sh debate
#       inputs for the two chosen sources, then LatentSync for every line of each person, both
#       people at once: brady on GPU_BRADY (0), watson on GPU_WATSON (1)
#
# Steps: check | inputs | latentsync | musetalk | smoke | all
# Settings:
#   GPU        CUDA_VISIBLE_DEVICES (default 0)
#   WAVS       a folder under ~/p3t/data/wavs (default smoke); WAVS_FROM=DIR links the WAVs of a
#              folder already on the pod (e.g. ~/p3v/out/voxcpm2/speak/debate) as WAVS
#   UPSCALERS  gfpgan (default) and/or lanczos, comma separated
#   ONLY       only inputs whose folder name contains this (e.g. stage_104899)
#   STEPS, GUIDANCE, SEED   LatentSync settings (20, 2.0 = the owner's choice of 15 Dec, 1247)
#   LOCK=0     skip the shared-card lock (flock ~/.gpu-<GPU>.lock around each model call)
#   FORCE=1    redo items that exist
# GPU memory: LatentSync >= 18 GB, MuseTalk < 8 GB, GFPGAN 2-4 GB; one model call at a time.
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
STEP="${1:-check}"
WAVS="${WAVS:-smoke}"
UPSCALERS="${UPSCALERS:-gfpgan}"
case "$STEP" in check|inputs|latentsync|musetalk|smoke|all|debate|sweep) ;; *) echo "unknown step $STEP"; exit 2;; esac
RUN="$P3T/code/talk/pod/lipsync_run.py"
PYR="$P3T/envs/restore/bin/python"
ARGS=(--root "$P3T" --wavs "$WAVS" --steps "${STEPS:-20}" --guidance "${GUIDANCE:-2.0}" --seed "${SEED:-1247}")
[ -n "${ONLY:-}" ] && ARGS+=(--only "$ONLY")
[ -n "${FORCE:-}" ] && ARGS+=(--force)
step() { echo; echo "== $(date +%H:%M:%S) $*"; }
gpu() { if [ "${LOCK:-1}" != 0 ] && command -v flock >/dev/null; then flock "$HOME/.gpu-$CUDA_VISIBLE_DEVICES.lock" "$@"; else "$@"; fi; }

if [ -n "${WAVS_FROM:-}" ]; then
  mkdir -p "$P3T/data/wavs/$WAVS"
  for w in "$WAVS_FROM"/AIGEN_line_*.wav; do ln -sf "$w" "$P3T/data/wavs/$WAVS/"; done
fi
touch "$P3T/out/.running"
trap 'rm -f "$P3T/out/.running"' EXIT
{
  step "step $STEP on GPU $CUDA_VISIBLE_DEVICES, WAVS=$WAVS ($(ls "$P3T/data/wavs/$WAVS" 2>/dev/null | wc -l) files); card now:"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
  case "$STEP" in
    check)
      ls "$P3T/data/sources"/*/*/meta.json | sed "s#$P3T/data/sources/##"
      "$P3T/envs/latentsync/bin/python" -c "import torch, diffusers, insightface; print('latentsync env ok, gpu', torch.cuda.is_available())"
      test -s "$P3T/repos/LatentSync/checkpoints/latentsync_unet.pt" && echo "latentsync weights ok"
      "$PYR" -c "import gfpgan, realesrgan, cv2; print('restore env ok')"
      if [ -x "$P3T/envs/musetalk/bin/python" ]; then
        "$P3T/envs/musetalk/bin/python" -c "import torch, mmpose; print('musetalk env ok, gpu', torch.cuda.is_available())" || echo "musetalk env broken"
      else echo "musetalk env: not installed"; fi ;;
    inputs) step "inputs ($UPSCALERS)"; gpu "$PYR" "$RUN" inputs "${ARGS[@]}" --upscalers "$UPSCALERS" ;;
    latentsync) step "LatentSync 1.6"; "$PYR" "$RUN" latentsync "${ARGS[@]}" ;;
    musetalk) step "MuseTalk 1.5"; "$PYR" "$RUN" musetalk "${ARGS[@]}" ;;
    smoke)
      step "smoke: inputs, then one LatentSync item"
      gpu "$PYR" "$RUN" inputs "${ARGS[@]}" --upscalers "$UPSCALERS"
      "$PYR" "$RUN" latentsync "${ARGS[@]}" --max-items 1 ;;
    sweep)
      # LatentSync settings side by side (OUT_TAG = the setting's name), brady and watson at once.
      # SWEEP: space-separated name:steps:guidance:deepcache(dc|none)
      : "${BRADY_SRC:?}" "${WATSON_SRC:?}"
      SWEEP="${SWEEP:-base:20:1.5:dc s40:40:1.5:dc g2:20:2.0:dc g25:20:2.5:dc nodc:20:1.5:none}"
      step "inputs ($UPSCALERS)"; "$PYR" "$RUN" inputs --root "$P3T" --wavs "$WAVS" --upscalers "$UPSCALERS"
      one() {   # $1 GPU, $2 source
        for S in $SWEEP; do
          IFS=: read -r T ST G DC <<< "$S"
          X="--enable_deepcache"; [ "$DC" = none ] && X=""
          step "sweep $T (steps $ST, guidance $G, deepcache $DC) on GPU $1: $2"
          CUDA_VISIBLE_DEVICES="$1" OUT_TAG="$T" LS_EXTRA="$X" NO_IDLE=1 "$PYR" "$RUN" latentsync --root "$P3T" \
            --wavs "$WAVS" --steps "$ST" --guidance "$G" --seed "${SEED:-1247}" --only "${2}__${UPSCALERS%%,*}"
        done
      }
      one "${GPU_BRADY:-0}" "$BRADY_SRC" &
      one "${GPU_WATSON:-1}" "$WATSON_SRC" &
      wait ;;
    debate)
      if [ -n "${PLAN:-}" ]; then           # the whole debate from the Mac's plan, both people at once
        PLANF="$PLAN"; [ -f "$PLANF" ] || PLANF="$P3T/data/plans/$PLAN"
        BASE=(--root "$P3T" --wavs "$WAVS" --steps "${STEPS:-20}" --guidance "${GUIDANCE:-2.0}" --seed "${SEED:-1247}")
        [ -n "${FORCE:-}" ] && BASE+=(--force)
        step "inputs ($UPSCALERS) for every source"
        "$PYR" "$RUN" inputs "${BASE[@]}" --upscalers "$UPSCALERS"
        step "LatentSync from the plan $(basename "$PLANF"): brady on GPU ${GPU_BRADY:-0}, watson on GPU ${GPU_WATSON:-1}"
        LS_WORK_TAG=-brady CUDA_VISIBLE_DEVICES="${GPU_BRADY:-0}" "$PYR" "$RUN" plan "${BASE[@]}" --plan "$PLANF" --person brady --upscalers "$UPSCALERS" &
        LS_WORK_TAG=-watson CUDA_VISIBLE_DEVICES="${GPU_WATSON:-1}" "$PYR" "$RUN" plan "${BASE[@]}" --plan "$PLANF" --person watson --upscalers "$UPSCALERS" &
        wait
        break_out=1
      fi
      [ -n "${break_out:-}" ] && { step "done (debate from plan)"; exit 0; }
      : "${BRADY_SRC:?set BRADY_SRC to the source folder name of brady}" "${WATSON_SRC:?set WATSON_SRC}"
      BASE=(--root "$P3T" --wavs "$WAVS" --steps "${STEPS:-20}" --guidance "${GUIDANCE:-2.0}" --seed "${SEED:-1247}")
      [ -n "${FORCE:-}" ] && BASE+=(--force)
      step "inputs ($UPSCALERS) for $BRADY_SRC and $WATSON_SRC"
      "$PYR" "$RUN" inputs "${BASE[@]}" --upscalers "$UPSCALERS"
      step "LatentSync, both at once: brady on GPU ${GPU_BRADY:-0}, watson on GPU ${GPU_WATSON:-1}"
      CUDA_VISIBLE_DEVICES="${GPU_BRADY:-0}" "$PYR" "$RUN" latentsync "${BASE[@]}" --only "${BRADY_SRC}__${UPSCALERS%%,*}" &
      CUDA_VISIBLE_DEVICES="${GPU_WATSON:-1}" "$PYR" "$RUN" latentsync "${BASE[@]}" --only "${WATSON_SRC}__${UPSCALERS%%,*}" &
      wait ;;
    all)
      step "inputs ($UPSCALERS)"; gpu "$PYR" "$RUN" inputs "${ARGS[@]}" --upscalers "$UPSCALERS"
      step "LatentSync 1.6"; "$PYR" "$RUN" latentsync "${ARGS[@]}"
      if [ -x "$P3T/envs/musetalk/bin/python" ]; then step "MuseTalk 1.5"; "$PYR" "$RUN" musetalk "${ARGS[@]}"
      else step "MuseTalk skipped (env not installed)"; fi ;;
  esac
  step "done ($STEP). On the Mac: bash pipeline3/talk/pod/pull.sh HOST PORT"
} 2>&1 | tee -a "$P3T/logs/run.log"
