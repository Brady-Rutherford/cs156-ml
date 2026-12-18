#!/usr/bin/env bash
# On the MAC: send the hand-token code and the encoded classes to the pod.
#   bash push.sh user@HOST [PORT] [SSH_KEY]
#
# Sent to ~/p3: this package's Python files, and private/data/handtoken (token ids of the masked,
# name-free streams, labels and times: one .npz per class, the manifest, meta.json, split.json).
# Never sent: Pipeline 1's tables, raw Forum data, the cookie, any .env file, transcripts as text.
set -euo pipefail
HOST="${1:?usage: push.sh user@host [port] [ssh_key]}"
PORT="${2:-22}"
KEY="${3:-}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new${KEY:+ -i $KEY}"
HERE="$(cd "$(dirname "$0")" && pwd)"
PKG="$(dirname "$HERE")"                                   # pipeline3/handtoken
DATA="${HT_DATA:-$PKG/../private/data/handtoken}"

[ -f "$DATA/split.json" ] && [ -f "$DATA/meta.json" ] || { echo "!! build and split first (see README)"; exit 1; }
n=$(ls "$DATA/streams" | grep -c '\.npz$')
echo "== code -> ~/p3/handtoken, $n encoded classes -> ~/p3/data"
$SSH "$HOST" 'mkdir -p p3/handtoken p3/data p3/runs'
rsync -az --delete --include '*.py' --include 'pod/' --include 'pod/*.sh' --exclude '*' -e "$SSH" "$PKG/" "$HOST:p3/handtoken/"
rsync -az --delete -e "$SSH" "$DATA/" "$HOST:p3/data/"
$SSH "$HOST" 'echo "on the pod: $(ls p3/data/streams | wc -l) classes, $(du -sh p3/data | cut -f1)"'
echo "done. Next, once per pod:"
echo "  ssh -p $PORT $HOST 'bash ~/p3/handtoken/pod/setup.sh'"
echo "then the six-step check (a few minutes), and read its speed and memory:"
echo "  ssh -p $PORT $HOST 'bash ~/p3/handtoken/pod/run.sh check'"
echo "then the real run, in the background so a sleeping Mac cannot stop it:"
echo "  ssh -p $PORT $HOST 'setsid nohup bash ~/p3/handtoken/pod/run.sh train </dev/null >>~/p3-run.log 2>&1 &'"
echo "  ssh -p $PORT $HOST 'tail -f ~/p3.log'"
