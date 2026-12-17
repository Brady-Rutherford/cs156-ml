#!/usr/bin/env bash
# On the MAC: send the talk code, the face sources and speech WAVs to the pod (~/p3t).
#   bash pipeline3/talk/pod/push.sh user@HOST PORT [SSH_KEY]
#   WHAT="code" bash ...                      # only some parts (default: code sources smoke)
#   WAVS_DIR=pipeline3/private/voices/pod/out/voxcpm2/speak/debate WAVS_NAME=debate WHAT=wavs bash ...
#
# Parts (all into ~/p3t on the pod):
#   code     pipeline3/talk/*.py and pod/ (public code; no tests)
#   sources  private/talk/lipsync/in/<person>/<variant>/: meta.json, base.png, frames/*.png
#            (talk.lipsync prep: stage stills with head motion, a stacked still, a real burst;
#            only Brady's and Watson's own faces; the contact sheets stay on the Mac)
#   smoke    data/wavs/smoke/: the two VoxCPM2 smoke WAVs, one per person, named as debate lines
#   plan     data/plans/: the lip-sync plan ($PLAN_FILE, from talk.assemble --plan-out)
#   wavs     data/wavs/$WAVS_NAME/: AIGEN_line_*.wav from $WAVS_DIR (voices/tts.py speak output).
#            If the voices job ran on this pod, skip this and use WAVS_FROM=... with run.sh.
# Never sent: class recordings, crops of anyone else, the AE caches, Forum data, any .env file.
set -euo pipefail
HOST="${1:?usage: push.sh user@host [port] [ssh_key]}"
PORT="${2:-22}"
KEY="${3:-}"
WHAT="${WHAT:-code sources smoke}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new${KEY:+ -i $KEY}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"                  # pipeline3/talk
P3="$(cd "$HERE/.." && pwd)"
PRIV="$P3/private"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
has() { [[ " $WHAT " == *" $1 "* ]]; }

$SSH "$HOST" 'mkdir -p p3t/code/talk p3t/data/sources p3t/data/wavs p3t/out p3t/logs'
if has code; then
  echo "== code -> ~/p3t/code/talk"
  rsync -az --delete --include '*.py' --include 'pod/' --include 'pod/*.sh' --include 'pod/*.py' --include 'pod/locks/' --include 'pod/locks/*' --exclude '*' \
    -e "$SSH" "$HERE/" "$HOST:p3t/code/talk/"
fi
if has sources; then
  IN="$PRIV/talk/lipsync/in"
  [ -d "$IN" ] || { echo "!! no sources: run  ../.venv/bin/python -m talk.lipsync prep  first"; exit 1; }
  echo "== face sources -> ~/p3t/data/sources ($(ls -d "$IN"/*/*/ | wc -l | tr -d ' ') variants)"
  rsync -az --delete --include '*/' --include 'meta.json' --include 'base.png' --include 'clip.mp4' --include 'f_*.png' --exclude '*' \
    -e "$SSH" "$IN/brady" "$IN/watson" "$HOST:p3t/data/sources/"
fi
if has smoke; then
  V="$PRIV/voices/pod/out/voxcpm2/smoke"
  mkdir -p "$STAGE/smoke"
  cp "$V/AIGEN_smoke_watson.wav" "$STAGE/smoke/AIGEN_line_000_watson.wav"
  cp "$V/AIGEN_smoke_brady.wav" "$STAGE/smoke/AIGEN_line_001_brady.wav"
  echo "== smoke WAVs -> ~/p3t/data/wavs/smoke"
  rsync -az --delete -e "$SSH" "$STAGE/smoke/" "$HOST:p3t/data/wavs/smoke/"
fi
if has plan; then
  : "${PLAN_FILE:?set PLAN_FILE to the plan written by talk.assemble --plan-out}"
  echo "== lip-sync plan -> ~/p3t/data/plans/$(basename "$PLAN_FILE")"
  $SSH "$HOST" 'mkdir -p p3t/data/plans'
  rsync -az -e "$SSH" "$PLAN_FILE" "$HOST:p3t/data/plans/"
fi
if has wavs; then
  : "${WAVS_DIR:?set WAVS_DIR to a folder of AIGEN_line_*.wav}"
  NAME="${WAVS_NAME:-debate}"
  echo "== $(ls "$WAVS_DIR"/AIGEN_line_*.wav | wc -l | tr -d ' ') line WAVs -> ~/p3t/data/wavs/$NAME"
  $SSH "$HOST" "mkdir -p p3t/data/wavs/$NAME"
  rsync -az --delete --include 'AIGEN_line_*.wav' --exclude '*' -e "$SSH" "$WAVS_DIR/" "$HOST:p3t/data/wavs/$NAME/"
fi
$SSH "$HOST" 'echo "on the pod: $(ls -d p3t/data/sources/*/*/ 2>/dev/null | wc -l) sources; wav sets: $(ls p3t/data/wavs | tr "\n" " ")"'
echo "done. Once per pod: ssh -p $PORT $HOST 'bash ~/p3t/code/talk/pod/setup.sh'"
