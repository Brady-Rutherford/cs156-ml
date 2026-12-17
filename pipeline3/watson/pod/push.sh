#!/usr/bin/env bash
# On the MAC: send what the Watson-GPT jobs need to the pod, into ~/p3w.
#   bash ~/cs156-ml/pipeline3/watson/pod/push.sh user@HOST [PORT] [SSH_KEY]
#
# 1. podstage.py builds exactly what goes up, in the pod's layout (pipeline3/private/pod_stage,
#    git-ignored), and prints counts only. It refuses if a class Watson-GPT is tested or
#    validated on appears in the classmates' rows or in Brady-GPT's training data.
# 2. Brady-GPT's own privacy gate (privacy_check.py, as its pod/push.sh runs it) must find 0
#    definite name hits in every text file that goes up, or nothing leaves the Mac. Watson's rows
#    are scanned without their first line, the tag "Answer as: Professor Watson", which names him
#    on purpose (build_data.py's scan leaves it out the same way); that copy is never sent.
# 3. rsync to ~/p3w (links copied as files), this folder's code to ~/p3w/watson, then the pod
#    checks every file against the sha256 list.
# Sent, about 716 MB: Watson-GPT's rows; Brady-GPT's 675 spoken test rows only; the classmates'
# rows for variant B; Brady-GPT's four 7B adapters; Brady-GPT's scripts and its pyproject.toml and
# uv.lock; Pipeline 2's per-answer losses (numbers). Never sent: raw class data, transcripts,
# context files, Brady-GPT's own train rows, any token or .env file.
set -euo pipefail
HOST="${1:?usage: push.sh user@host [port] [ssh_key]}"
PORT="${2:-22}"
KEY="${3:-}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new${KEY:+ -i $KEY}"
W="$(cd "$(dirname "$0")/.." && pwd)"        # pipeline3/watson
P3="$(cd "$W/.." && pwd)"                    # pipeline3
BG="${BRADY_GPT_DIR:-$HOME/ai_lab/experiments/brady-gpt}"
PY="${PY:-$P3/../.venv/bin/python}"
STAGE="$P3/private/pod_stage"
GATE="$P3/private/pod_gate"
trap 'rm -rf "$GATE"' EXIT

echo "== what goes up (counts only)"
(cd "$P3" && BRADY_GPT_DIR="$BG" "$PY" -m watson.podstage --out "$STAGE" --gate "$GATE")

echo "== privacy gate: nothing leaves the Mac unless it finds 0 definite name hits"
(cd "$BG" && uv run --project ~/cs156-ml python privacy_check.py "$GATE" "$STAGE/data/brady" "$STAGE/data/classmates" \
  2>/dev/null | grep "privacy scan")

echo "== rsync on the pod (some images lack it)"
$SSH "$HOST" 'command -v rsync >/dev/null 2>&1 || { S=""; [ "$(id -u)" -ne 0 ] && S=sudo; \
  $S apt-get update -qq >/dev/null && $S env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync >/dev/null; }'

echo "== data, adapters, Brady-GPT's scripts -> ~/p3w; this code -> ~/p3w/watson"
$SSH "$HOST" 'mkdir -p p3w/watson'
rsync -azL -e "$SSH" "$STAGE/" "$HOST:p3w/"
rsync -az --delete --exclude '__pycache__' --exclude '*.pyc' -e "$SSH" "$W/" "$HOST:p3w/watson/"
$SSH "$HOST" 'cd p3w && sha256sum --quiet -c SHA256SUMS && echo "all $(wc -l < SHA256SUMS) files arrived whole"'
mkdir -p "$P3/private/runs/watson"
cp "$STAGE/manifest.json" "$P3/private/runs/watson/push-manifest-$(date +%Y%m%d-%H%M).json"
echo "done. Next, on the pod:  bash ~/p3w/watson/pod/setup.sh   (once per pod)"
echo "then:  tmux new -s p3w   and   bash ~/p3w/watson/pod/run.sh"
