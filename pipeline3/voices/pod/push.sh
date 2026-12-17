#!/usr/bin/env bash
# On the MAC: send the voices code and data to the pod (~/p3v).
#   bash pipeline3/voices/pod/push.sh user@HOST PORT [SSH_KEY]
#   WHAT="code extra" bash ...           # only some parts (default: code clips extra checks scripts,
#                                        # plus ckpt when CKPT is set)
#   WHAT="code ft" bash ...              # the fine-tuning sets (FT_PEOPLE="watson": only his)
#   CKPT="brady/r2/step_0000650" bash ... # a fresh pod: everything run.sh speak needs
#
# Parts (all into ~/p3v on the pod):
#   code     this folder's code and pod scripts (public; no tests)
#   clips    data/clips/: the zero-shot reference and held-out WAV clips of Brady and Watson
#            (24 kHz mono) and a slim index.jsonl (clip id, person, split, file, duration,
#            words, confidence, SNR, transcript)
#   extra    data/clips/extra/<person>/: the person's own recordings cut at pauses
#            (extra_ref.py) and extra_index.jsonl (no transcript yet: `run.sh extra` adds it)
#   ft       data/ft/<person>/: each person's fine-tuning clips (ft_data.py) and their index
#            (split, file, duration, transcript, source)
#   ckpt     LoRA checkpoints kept on the Mac (pulled with FT_WEIGHTS=...) back into
#            ~/p3v/runs/ft/<person>/<run>/ckpt/<step>/: CKPT="brady/r2/step_0000650 watson/r1/step_0000650"
#            (weights and config only: enough to synthesise, not to resume training)
#   checks   the reference choices made on the earlier pod (chosen_refs.json, accent_refs.json,
#            refs.json from private/voices/pod/out/checks/), so a new pod uses exactly the same
#            references (never overwrites files already on the pod)
#   scripts  data/scripts/: debate scripts, JSON lines {speaker, text}, after a format check
# Never sent: Pipeline 1's tables, Forum data, signed URLs, the cookie, any .env file, anyone
# else's audio.
set -euo pipefail
HOST="${1:?usage: push.sh user@host [port] [ssh_key]}"
PORT="${2:-22}"
KEY="${3:-}"
WHAT="${WHAT:-code clips extra checks scripts${CKPT:+ ckpt}}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new${KEY:+ -i $KEY}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"                 # pipeline3/voices
P3="$(cd "$HERE/.." && pwd)"
PY="$(cd "$P3/.." && pwd)/.venv/bin/python"
PRIV="$P3/private/voices"
STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
has() { [[ " $WHAT " == *" $1 "* ]]; }

$SSH "$HOST" 'mkdir -p p3v/code/voices p3v/data/clips/extra p3v/data/scripts p3v/data/ft p3v/out p3v/logs'
if has code; then
  echo "== code -> ~/p3v/code/voices"
  rsync -az --delete --exclude '__pycache__' --exclude '*.pyc' --exclude 'tests' -e "$SSH" "$HERE/" "$HOST:p3v/code/voices/"
fi
if has clips; then
  echo "== clips (export refuses if a clip is missing or a transcript has a masked name)"
  "$PY" "$HERE/extract_clips.py" export --dest "$STAGE"
  rsync -az --delete --exclude 'heyman_real/' --include '*/' --include '*.wav' --exclude '*' -e "$SSH" "$PRIV/clips/brady" "$PRIV/clips/watson" "$HOST:p3v/data/clips/"
  rsync -az -e "$SSH" "$STAGE/index.jsonl" "$HOST:p3v/data/clips/index.jsonl"
fi
if has extra; then
  for d in "$PRIV"/extra_ref/*/cuts; do
    [ -f "$d/index.jsonl" ] || continue
    person="$(basename "$(dirname "$d")")"
    echo "== extra recordings of $person -> ~/p3v/data/clips/extra/$person"
    $SSH "$HOST" "mkdir -p p3v/data/clips/extra/$person"
    rsync -az --delete --include '*.wav' --exclude '*' -e "$SSH" "$d/" "$HOST:p3v/data/clips/extra/$person/"
    cat "$d/index.jsonl" >> "$STAGE/extra_index.jsonl"
  done
  if [ -f "$STAGE/extra_index.jsonl" ]; then
    # keep transcripts the pod already made (run.sh extra) unless the cuts changed
    $SSH "$HOST" "test -f p3v/data/clips/extra_index.jsonl && cat p3v/data/clips/extra_index.jsonl" > "$STAGE/pod_extra.jsonl" || true
    "$PY" - "$STAGE/extra_index.jsonl" "$STAGE/pod_extra.jsonl" <<'PYEOF'
import json, sys
new = [json.loads(x) for x in open(sys.argv[1]) if x.strip()]
try:
    old = {r["clip_id"]: r for r in (json.loads(x) for x in open(sys.argv[2]) if x.strip())}
except FileNotFoundError:
    old = {}
for r in new:
    o = old.get(r["clip_id"])
    if o and o.get("text") and abs(o.get("dur_s", 0) - r["dur_s"]) < 1e-3:
        r["text"], r["text_source"] = o["text"], o.get("text_source")
with open(sys.argv[1], "w") as f:
    for r in new:
        f.write(json.dumps(r) + "\n")
print(f"{len(new)} extra clips, {sum(1 for r in new if r.get('text'))} already transcribed on the pod")
PYEOF
    rsync -az -e "$SSH" "$STAGE/extra_index.jsonl" "$HOST:p3v/data/clips/extra_index.jsonl"
  fi
fi
if has ft; then
  sent=0
  for FT in "$PRIV"/ft/*/; do
    FT="${FT%/}"; person="$(basename "$FT")"
    if [ -n "${FT_PEOPLE:-}" ] && [[ " $FT_PEOPLE " != *" $person "* ]]; then continue; fi
    [ -f "$FT/index.jsonl" ] || { echo "(no finished fine-tuning set for $person: skipped)"; continue; }
    echo "== fine-tuning set -> ~/p3v/data/ft/$person ($(wc -l < "$FT/index.jsonl" | tr -d ' ') clips)"
    $SSH "$HOST" "mkdir -p p3v/data/ft/$person"
    rsync -az --delete --include 'wav/' --include 'wav/*.wav' --include 'index.jsonl' --exclude '*' -e "$SSH" "$FT/" "$HOST:p3v/data/ft/$person/"
    sent=$((sent + 1))
  done
  [ "$sent" -gt 0 ] || { echo "!! no fine-tuning index: run extract_clips.py ft-finish first"; exit 1; }
fi
if has ckpt; then
  [ -n "${CKPT:-}" ] || { echo "!! WHAT=ckpt needs CKPT=\"person/run/step_XXXXXXX ...\""; exit 1; }
  for c in $CKPT; do
    person="${c%%/*}"; rest="${c#*/}"; run="${rest%%/*}"; stp="${rest#*/}"
    src="$PRIV/pod/runs/ft/$person/$run/ckpt/$stp"
    [ -f "$src/lora_config.json" ] || { echo "!! no checkpoint on this Mac at $src"; exit 1; }
    echo "== LoRA checkpoint $person $run $stp -> ~/p3v/runs/ft/$person/$run/ckpt/$stp"
    $SSH "$HOST" "mkdir -p p3v/runs/ft/$person/$run/ckpt/$stp"
    rsync -az --include 'lora_weights.*' --include 'lora_config.json' --exclude '*' -e "$SSH" "$src/" "$HOST:p3v/runs/ft/$person/$run/ckpt/$stp/"
  done
fi
if has checks; then
  C="$PRIV/pod/out/checks"
  files=""; for f in chosen_refs.json accent_refs.json refs.json; do [ -f "$C/$f" ] && files="$files $C/$f"; done
  if [ -n "$files" ]; then
    echo "== reference choices from the earlier pod ->  ~/p3v/out/checks (existing files kept)"
    $SSH "$HOST" 'mkdir -p p3v/out/checks'
    # shellcheck disable=SC2086
    rsync -az --ignore-existing -e "$SSH" $files "$HOST:p3v/out/checks/"
  else
    echo "(no pulled reference choices on this Mac: run.sh refs and accent will make them)"
  fi
fi
if has scripts; then
  if [ -z "${SCRIPTS:-}" ] && [ -d "$PRIV/scripts" ]; then
    SCRIPTS="$(find "$PRIV/scripts" -maxdepth 1 -name '*.jsonl' | sort | tr '\n' ' ')"
  fi
  if [ -n "${SCRIPTS:-}" ]; then
    echo "== debate scripts: $(echo $SCRIPTS | wc -w | tr -d ' ') file(s)"
    # shellcheck disable=SC2086
    (cd "$P3" && "$PY" -c "import sys; from voices import tts; [print(p.split('/')[-1], len(tts.read_script(p)), 'lines') for p in sys.argv[1:]]" $SCRIPTS)
    # shellcheck disable=SC2086
    rsync -az -e "$SSH" $SCRIPTS "$HOST:p3v/data/scripts/"
  fi
fi
$SSH "$HOST" 'echo "on the pod: $(find p3v/data/clips -name "*.wav" | wc -l) clips, $(find p3v/data/ft -name "*.wav" 2>/dev/null | wc -l) fine-tuning clips, $(ls p3v/data/scripts 2>/dev/null | wc -l) scripts"'
echo "done."
