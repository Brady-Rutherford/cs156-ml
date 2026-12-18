#!/usr/bin/env bash
# On the POD: the voice jobs, one process at a time, on one GPU. Logs to ~/p3v/logs/run.log.
#   tmux new -s voices                    (detach: Ctrl-b then d; back: tmux attach -t voices)
#   GPU=0 bash ~/p3v/code/voices/pod/run.sh stage1
#
# Steps:
#   refs      speaker embeddings of the real clips: consistency flags, the reference clip per
#             person, real-vs-real ceilings, the Brady-vs-Watson floor, Whisper on real clips
#   extra     Whisper transcripts of the person's own extra recordings (quiet-room clips)
#   accent    the accent check: real clips (classroom and clean), every generated clip, the
#             accent-based reference choice (needs setup_accent.sh)
#   smoke     one sentence per person per model                       (default settings)
#   listen    N_LISTEN held-out sentences per person per model        (default settings)
#   variants  Brady's accent set (5 held-out + 3 vowel sentences) for every model and every
#             variant in VARIANTS_<model>, and Watson's 5 held-out sentences for WATSON_VARIANTS
#   heyman    Watson's catchphrase set (3 "Hey man, ..." sentences) for every variant in HEYMAN_VARIANTS
#   speak     THE DEBATE, final (voices/debate.py): SCRIPT (a file in ~/p3v/data/scripts, or a path),
#             several takes per line, every take scored (Whisper WER, similarity, whisper/breathiness,
#             rate; Brady: accent, when ~/p3v/envs/accent exists), the best passing take picked.
#             Voices: SPEAK_BRADY (default ft:r2:650:accent+long), SPEAK_WATSON (default voxcpm2@heyman;
#             his fine-tune: ft:r1:650:heyman or ft:r1:650:long). 4 takes per voice, split over its
#             references (SEEDS_BRADY / SEEDS_WATSON: seeds per reference); lines without a passing take
#             get new seeds, up to MAX_ROUNDS (3), then it stops with the list. OVERRIDE="12=take3"
#             picks by hand (see picks.csv). Output ~/p3v/out/speak/<script>/.
#             REVOICE="20" voices only those lines again (an edited script), in <script>@revoice/;
#             then pull and merge on the Mac (debate.py merge).
#   score     similarity and WER of everything generated, with the real clips as a baseline
#   all       refs, smoke, listen, score (and speak if SCRIPT is set): the first run
#   stage1    extra, accent, variants, score, accent: the accent comparison
# Settings: GPU (CUDA_VISIBLE_DEVICES, default 0), MAX_GPU_GB (cap per process, default 20; the
# models need under 10), MODELS (default "voxcpm2 qwen3tts"; add maskgct after setup_maskgct.sh), N_LISTEN (5),
# FORCE=1 redoes files that exist, LOCK=0 skips the shared-card lock, NONET=1 runs every step
# without a network (needs root and `unshare`: a library that tries to phone home then fails).
# Every step runs with the Hugging Face hub offline (env.sh); only setup*.sh download.
# Dry run without any model (plumbing only, CPU): MODELS=fake CHECKS_FAKE=1 bash run.sh stage1
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
STEP="${1:-all}"
MODELS="${MODELS:-voxcpm2 qwen3tts}"
MAX_GPU_GB="${MAX_GPU_GB:-20}"
N_LISTEN="${N_LISTEN:-5}"
# (more: accent+long, longref, promptonly, cfg1.5, steps20 for voxcpm2; accent, accent+long, clean+long, auto, cool for qwen3tts)
VARIANTS_voxcpm2="${VARIANTS_voxcpm2:-default long accent clean clean+long refonly cfg3}"
VARIANTS_qwen3tts="${VARIANTS_qwen3tts:-default long clean xvec}"
VARIANTS_maskgct="${VARIANTS_maskgct:-default accent clean cfg3}"
VARIANTS_f5tts="${VARIANTS_f5tts:-default accent clean cfg3}"
VARIANTS_fake="${VARIANTS_fake:-default long accent clean}"
WATSON_VARIANTS="${WATSON_VARIANTS:-default long}"
HEYMAN_VARIANTS="${HEYMAN_VARIANTS:-default heyman}"
SPEAK_BRADY="${SPEAK_BRADY:-ft:r2:650:accent+long}"
SPEAK_WATSON="${SPEAK_WATSON:-voxcpm2@heyman}"
SEEDS_BRADY="${SEEDS_BRADY:-}"; SEEDS_WATSON="${SEEDS_WATSON:-}"; MAX_ROUNDS="${MAX_ROUNDS:-3}"
REVOICE="${REVOICE:-}"
EXTRA=""; [ -n "${FORCE:-}" ] && EXTRA="--force"
case "$STEP" in refs|extra|accent|smoke|listen|variants|heyman|speak|score|all|stage1) ;; *) echo "unknown step $STEP"; exit 2;; esac

LOCKFILE="$HOME/.gpu-$CUDA_VISIBLE_DEVICES.lock"
wrap() {                      # the shared-card lock, then (optionally) no network
  local pre=()
  [ "${LOCK:-1}" != 0 ] && pre+=(flock "$LOCKFILE")
  if [ -n "${NONET:-}" ]; then
    command -v unshare >/dev/null && [ "$(id -u)" -eq 0 ] || { echo "!! NONET needs root and unshare"; exit 1; }
    pre+=(unshare -n)
  fi
  "${pre[@]+"${pre[@]}"}" "$@"
}
envof() { case "$1" in voxcpm2) echo voxcpm;; qwen3tts) echo qwen;; maskgct) echo maskgct;; f5tts) echo f5;; fake) echo "${FAKE_ENV:-eval}";; *) echo "unknown model $1" >&2; exit 2;; esac; }
tts() { local m="$1"; shift; wrap "$P3V/envs/$(envof "$m")/bin/python" -m voices.tts "$@" --root "$P3V" --model "$m" --max-gpu-gb "$MAX_GPU_GB" $EXTRA; }
checks() { wrap "$P3V/envs/eval/bin/python" -m voices.checks "$@" --root "$P3V" --max-gpu-gb "$MAX_GPU_GB" ${CHECKS_FAKE:+--fake}; }
accent() {
  local env="$P3V/envs/accent/bin/python"; [ -n "${CHECKS_FAKE:-}" ] && env="$P3V/envs/eval/bin/python"
  wrap "$env" -m voices.checks accent --root "$P3V" --max-gpu-gb "$MAX_GPU_GB" ${CHECKS_FAKE:+--fake}
}
want() { [ "$STEP" = "$1" ] || { [ "$STEP" = all ] && [[ " refs smoke listen speak score " == *" $1 "* ]]; } \
         || { [ "$STEP" = stage1 ] && [[ " extra accent variants score " == *" $1 "* ]]; }; }
step() { echo; echo "== $(date +%H:%M:%S) $*"; }

SCRIPT_PATH=""
if [ -n "${SCRIPT:-}" ]; then
  SCRIPT_PATH="$SCRIPT"; [ -f "$SCRIPT_PATH" ] || SCRIPT_PATH="$P3V/data/scripts/$SCRIPT"
  [ -f "$SCRIPT_PATH" ] || { echo "!! no script $SCRIPT"; exit 1; }
fi
[ "$STEP" = speak ] && [ -z "$SCRIPT_PATH" ] && { echo "!! speak needs SCRIPT=..."; exit 1; }

cd "$P3V/code"
touch "$P3V/out/.running"
trap 'rm -f "$P3V/out/.running"' EXIT
{
  step "step $STEP on GPU $CUDA_VISIBLE_DEVICES (cap ${MAX_GPU_GB} GB per process; hub offline=${HF_HUB_OFFLINE:-0}); the card now:"
  nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
  if want refs; then step "refs: the real clips through the speaker models and Whisper"; checks refs; fi
  if want extra; then step "extra: Whisper transcripts of the extra recordings"; checks transcribe-extra; fi
  if want accent; then step "accent check (real clips first; generated ones if any)"; accent; fi
  for M in $MODELS; do
    if want smoke; then step "smoke: $M"; tts "$M" smoke; fi
    if want listen; then step "listen: $M ($N_LISTEN held-out sentences per person)"; tts "$M" listen --n "$N_LISTEN"; fi
    if want variants; then
      VS="VARIANTS_$M"
      for V in ${!VS}; do
        step "accent set: $M, variant $V (brady)"
        tts "$M" accent --people brady --variant "$V" || echo "!! $M variant $V failed (see above); going on"
      done
      for V in $WATSON_VARIANTS; do
        case "$V" in default) ;; *) step "listen: $M, variant $V (watson)"
          tts "$M" listen --people watson --n "$N_LISTEN" --variant "$V" || echo "!! $M variant $V (watson) failed; going on";; esac
      done
    fi
    if want heyman; then
      for V in $HEYMAN_VARIANTS; do
        step "catchphrase set: $M, variant $V (watson)"
        tts "$M" heyman --variant "$V" || echo "!! $M variant $V (heyman) failed; going on"
      done
    fi
  done
  if want speak && [ -n "$SCRIPT_PATH" ]; then
    VX="$P3V/envs/voxcpm/bin/python"; AX="$P3V/envs/accent/bin/python"
    [ -n "${SPEAK_FAKE:-}" ] && { VX="$P3V/envs/eval/bin/python"; AX="$VX"; }
    DB=(--root "$P3V" --script "$SCRIPT_PATH" ${REVOICE:+--revoice "$REVOICE"})
    SD="$P3V/out/speak/$(basename "$SCRIPT_PATH" .jsonl)${REVOICE:+@revoice}"
    NOACC=""
    if [ ! -x "$AX" ]; then
      NOACC="--no-accent"; echo "(no accent environment: Brady's takes are ranked without the accent score)"
    fi
    rnd=0; LINES="$REVOICE"
    "$VX" -m voices.debate text "${DB[@]}"
    while :; do
      step "speak: takes, round $rnd${LINES:+ (lines $LINES)}; brady $SPEAK_BRADY, watson $SPEAK_WATSON"
      wrap "$VX" -m voices.debate takes "${DB[@]}" --brady "$SPEAK_BRADY" --watson "$SPEAK_WATSON" \
        ${SEEDS_BRADY:+--seeds-brady "$SEEDS_BRADY"} ${SEEDS_WATSON:+--seeds-watson "$SEEDS_WATSON"} \
        --round "$rnd" ${LINES:+--lines "$LINES"} --max-gpu-gb "$MAX_GPU_GB" ${SPEAK_FAKE:+--fake}
      step "speak: scores (Whisper WER, similarity, voicing, rate${NOACC:+; no accent score})"
      wrap "$P3V/envs/eval/bin/python" -m voices.debate score "${DB[@]}" --max-gpu-gb "$MAX_GPU_GB" ${SPEAK_FAKE:+--fake}
      [ -z "$NOACC" ] && wrap "$AX" -m voices.debate accent "${DB[@]}" --max-gpu-gb "$MAX_GPU_GB" ${SPEAK_FAKE:+--fake}
      step "speak: pick"
      set +e
      "$VX" -m voices.debate pick "${DB[@]}" ${OVERRIDE:+--override "$OVERRIDE"} $NOACC
      rc=$?
      set -e
      [ "$rc" -eq 0 ] && break
      [ "$rc" -ne 3 ] && { echo "!! pick failed ($rc)"; exit 1; }
      rnd=$((rnd + 1))
      LINES="$("$VX" -c 'import json,sys; print(",".join(map(str, json.load(open(sys.argv[1]))["lines"])))' "$SD/needs.json")"
      if [ "$rnd" -ge "$MAX_ROUNDS" ]; then
        echo "!! no passing take after $MAX_ROUNDS rounds for lines: $LINES. See $SD/picks.csv, then OVERRIDE=line=takeN"
        exit 1
      fi
    done
  fi
  if want score; then step "score: similarity and WER"; checks score; fi
  if [ "$STEP" = stage1 ]; then step "accent check again, now with every clone"; accent; fi
  step "done ($STEP). On the Mac: bash pipeline3/voices/pod/pull.sh HOST PORT"
} 2>&1 | tee -a "$P3V/logs/run.log"
touch "$P3V/out/.done-$STEP"
