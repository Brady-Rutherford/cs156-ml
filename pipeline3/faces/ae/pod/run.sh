#!/usr/bin/env bash
# On the POD, after setup.sh: the 48 px ladder exactly as on the Mac, then the evaluation.
#   tmux new -s p3a                    (detach: Ctrl-b then d; back: tmux attach -t p3a)
#   bash ~/p3a/code/faces/ae/pod/run.sh                     # STEPS="check ladder1 ladder2 swap evaluate"
#   STEPS="ladder2" CUDA_VISIBLE_DEVICES=0 bash ~/p3a/code/faces/ae/pod/run.sh
#   STEPS="swap" CUDA_VISIBLE_DEVICES=1 bash ~/p3a/code/faces/ae/pod/run.sh   # the other card, at the same time
#   LOCK=0 ...                          # run beside whatever holds the card (needs < 3 GB of it)
#
# Steps (the Mac's commands and defaults; every run continues where it stopped, finished runs are
# skipped, so rerunning the same command after any stop goes on from there):
#   check     2 short epochs of conv k=64 and swap k=64 on 2,000 images: seconds per epoch, memory
#   ladder1   faces.ae.train --models pca,linear,dense --ks 8,16,32,64,128
#   ladder2   faces.ae.train --models conv,dae,vae --ks 8,16,32,64,128
#   swap      faces.ae.train --models swap --ks 128
#   evaluate  faces.ae.evaluate on the held-out (test) classes -> ~/p3a/eval
# The higher-resolution ladder (main-stage video; needs data/stage96.npz and data/stage48.npz,
# built on the Mac by faces.ae.stage_data and sent by push.sh). Not in the default STEPS:
#   stage     96 px: PCA to k=512; conv, denoising and the sharper-loss conv at k 64,128,256
#             (one more down/up stage: --ch 32,64,128,256,256); the two-decoder model at k=256
#   stage48   the same frames at 48 px: conv k=128 (what resolution buys, same faces)
#   evalstage faces.ae.evaluate on the stage test split -> ~/p3a/eval_stage (and eval_stage48)
#   stagereset  moves runs_stage*, eval_stage* aside (to *_legacy_<time>; nothing deleted), so the
#             stage steps retrain on a rebuilt cache instead of skipping finished runs
# Transfer learning (faces/ae/latent.py), in the LatentSync environment ($LS_PY, default
# ~/p3t/envs/latentsync/bin/python) with its Hugging Face cache, offline (stabilityai/sd-vae-ft-mse
# at the pinned revision; nothing is downloaded). Needs the stage frames and the manifest (push.sh):
#   lencode   every cache row's 128 px square through the pretrained encoder, once -> latent/latents.npz
#   lfit      latent PCA and latent autoencoders (k 16..512; joint, per person), the pixel-loss
#             variant, the decoder's last block fine-tuned (with and without our model), the swap
#   lreport   every rung and the pixel-space models on the same held-out frames -> latent_eval/
# Logs to ~/p3a.log; each run has runs/<model>_k<k>/log.jsonl (one line per epoch).
# Sharing a card: every GPU job holds ~/.gpu-<CUDA_VISIBLE_DEVICES>.lock (~/.gpu-all.lock when
# unset), the same lock the other pipelines' scripts take, so jobs on one card do not overlap.
# LOCK=0 skips the lock: these jobs need under 3 GB of GPU memory and about 2 GB of RAM each.
set -uo pipefail
A="${P3A:-$HOME/p3a}"
PY="$A/venv/bin/python"
LOG="${LOG:-$HOME/p3a.log}"
STEPS="${STEPS:-check ladder1 ladder2 swap evaluate}"
KS="8,16,32,64,128"
LOCKFILE="${GPU_LOCK:-$HOME/.gpu-${CUDA_VISIBLE_DEVICES:-all}.lock}"
export PYTHONPATH="$A/code" OMP_NUM_THREADS="${THREADS:-8}" MPLBACKEND=Agg
cd "$A/code" || exit 1
[ -x "$PY" ] || { echo "!! no $PY: run setup.sh first"; exit 1; }
step() { echo "== $(date +%H:%M:%S) $*" | tee -a "$LOG"; }
: > "$A/RUNNING"
trap 'rm -f "$A/RUNNING"' EXIT

job() {  # label, then the python module and its arguments
  local label=$1; shift
  if [ "${LOCK:-1}" = 0 ] || ! command -v flock >/dev/null 2>&1; then
    step "$label (no GPU lock)"
    "$PY" -m "$@" 2>&1 | tee -a "$LOG"
  else
    step "$label (GPU lock $LOCKFILE)"
    flock "$LOCKFILE" "$PY" -m "$@" 2>&1 | tee -a "$LOG"
  fi
  local code=${PIPESTATUS[0]}
  [ "$code" = 0 ] || { step "$label FAILED (exit $code). Fix it and run again: finished runs are kept."; exit "$code"; }
}

TRAIN=(faces.ae.train --data "$A/data/faces48.npz" --out "$A/runs" --device cuda)
LS_PY="${LS_PY:-$HOME/p3t/envs/latentsync/bin/python}"
ljob() {  # job() in the LatentSync environment, offline, with the talk pod's model cache
  local label=$1; shift
  [ -x "$LS_PY" ] || { step "$label: no $LS_PY (the talk pod's LatentSync environment)"; exit 1; }
  local env=(env HF_HOME="${LS_HF_HOME:-$HOME/p3t/cache/hf}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
             HF_HUB_DISABLE_TELEMETRY=1 PYTHONPATH="$A/code")
  if [ "${LOCK:-1}" = 0 ] || ! command -v flock >/dev/null 2>&1; then
    step "$label (no GPU lock)"
    "${env[@]}" "$LS_PY" -m "$@" 2>&1 | tee -a "$LOG"
  else
    step "$label (GPU lock $LOCKFILE)"
    flock "$LOCKFILE" "${env[@]}" "$LS_PY" -m "$@" 2>&1 | tee -a "$LOG"
  fi
  local code=${PIPESTATUS[0]}
  [ "$code" = 0 ] || { step "$label FAILED (exit $code). Fix it and run again: finished rungs are kept."; exit "$code"; }
}
for s in $STEPS; do
  case $s in
    check)
      rm -rf "$A/runs_check"
      job "check: 2 epochs of conv and swap, k=64, 2,000 images" faces.ae.train --data "$A/data/faces48.npz" \
        --out "$A/runs_check" --device cuda --models conv,swap --ks 64 --limit 2000 --epochs 2
      "$PY" - "$A/runs_check" <<'PYEOF' | tee -a "$LOG"
import json, sys
from pathlib import Path
for d in sorted(Path(sys.argv[1]).iterdir()):
    rows = [json.loads(s) for s in (d / "log.jsonl").read_text().splitlines()]
    sec = rows[-1]["sec"]                          # the second epoch (the first includes warm-up)
    full = sec * 24945 / 2000                      # the full training set per epoch
    epochs = {"conv": 60, "swap": 200}[d.name.split("_k")[0]]
    print(f"{d.name}: {sec:.2f} s per epoch on 2,000 images -> about {full:.0f} s per full epoch, "
          f"{full * epochs / 60:.0f} min for {epochs} epochs")
PYEOF
      nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader | tee -a "$LOG" ;;
    ladder1)  job "ladder 1: pca, linear, dense" "${TRAIN[@]}" --models pca,linear,dense --ks "$KS" ;;
    ladder2)  job "ladder 2: conv, dae, vae" "${TRAIN[@]}" --models conv,dae,vae --ks "$KS" ;;
    swap)     job "two-decoder model" "${TRAIN[@]}" --models swap --ks 128 ;;
    evaluate) job "evaluate (test classes)" faces.ae.evaluate --runs "$A/runs" --data "$A/data/faces48.npz" \
                --out "$A/eval" --device cuda --yunet "$A/models/face_detection_yunet_2023mar.onnx" ;;
    stage)
      S96=(faces.ae.train --data "$A/data/stage96.npz" --out "$A/runs_stage" --device cuda --ch 32,64,128,256,256)
      job "stage 96 px: pca to k=512" "${S96[@]}" --models pca --ks 512 --k-max 512
      job "stage 96 px: conv, dae, sharp" "${S96[@]}" --models conv,dae,sharp --ks 64,128,256 --epochs 150
      job "stage 96 px: two-decoder" "${S96[@]}" --models swap --ks 256 --epochs 300 ;;
    stage48)
      job "stage 48 px: conv k=128" faces.ae.train --data "$A/data/stage48.npz" --out "$A/runs_stage48" \
        --device cuda --models pca,conv --ks 128 --epochs 150 ;;
    evalstage)
      job "evaluate stage 96 px" faces.ae.evaluate --runs "$A/runs_stage" --data "$A/data/stage96.npz" \
        --out "$A/eval_stage" --device cuda --grid-k 128 --yunet "$A/models/face_detection_yunet_2023mar.onnx"
      job "evaluate stage 48 px" faces.ae.evaluate --runs "$A/runs_stage48" --data "$A/data/stage48.npz" \
        --out "$A/eval_stage48" --device cuda --grid-k 128 --no-probe ;;
    stagereset)
      tag="legacy_$(date +%m%d-%H%M)"
      for d in runs_stage runs_stage48 eval_stage eval_stage48; do
        [ -d "$A/$d" ] && mv "$A/$d" "$A/${d}_$tag" && step "moved $d -> ${d}_$tag"
      done ;;
    lencode)  ljob "latent: encode every frame once (pretrained VAE)" faces.ae.latent encode --root "$A" ;;
    lfit)     ljob "latent: rungs b-e" faces.ae.latent fit --root "$A" ;;
    lreport)  ljob "latent: report on the held-out frames" faces.ae.latent report --root "$A" ;;
    *) step "unknown step '$s' (known: check ladder1 ladder2 swap evaluate stage stage48 evalstage stagereset lencode lfit lreport)"; exit 2 ;;
  esac
done
step "steps done: $STEPS. On the Mac: bash pipeline3/faces/ae/pod/pull.sh HOST PORT"
