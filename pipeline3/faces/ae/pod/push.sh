#!/usr/bin/env bash
# On the MAC: send the face-autoencoder code and the 48 px cache to the pod, into ~/p3a.
#   bash pipeline3/faces/ae/pod/push.sh user@HOST [PORT] [SSH_KEY]
#
# Sent (about 250 MB, more with the stage caches): private/faces/ae_data/faces48.npz (48 x 48 crops of the two people only,
# the owner and Prof. Watson, both with permission; per image: person, class, split, time,
# speaking) and the public YuNet face-detector file (OpenCV Zoo, for the evaluator's landmark
# check), plus the code: faces/__init__.py, faces/camera_off.py, faces/ae/ (Python, tests, pod/).
# Never sent: the JPEG crops, the crop index, the flagged lists, stage or burst frames, runs.
# Before anything leaves, a gate checks the cache: only the two people, and none of the rows in
# private/faces/camera_off.csv (the purge record). Then every file is checked by sha256 on the pod.
set -euo pipefail
HOST="${1:?usage: push.sh user@host [port] [ssh_key]}"
PORT="${2:-22}"
KEY="${3:-}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new${KEY:+ -i $KEY}"
AE="$(cd "$(dirname "$0")/.." && pwd)"          # pipeline3/faces/ae
P3="$(cd "$AE/../.." && pwd)"                    # pipeline3
PY="${PY:-$P3/../.venv/bin/python}"
CACHE="${CACHE:-$P3/private/faces/ae_data/faces48.npz}"
# the main-stage caches (faces/ae/stage_data.py), sent too when they exist
EXTRA_CACHES=()
for c in stage96 stage48 stage128; do
  [ -f "$P3/private/faces/ae_data/$c.npz" ] && EXTRA_CACHES+=("$P3/private/faces/ae_data/$c.npz")
done
YUNET="$P3/private/models/face_detection_yunet_2023mar.onnx"
STAGE="$P3/private/pod_stage_ae"
rm -rf "$STAGE"; mkdir -p "$STAGE/data" "$STAGE/models" "$STAGE/code/faces"
trap 'rm -rf "$STAGE"' EXIT

echo "== gate: the cache holds only the two people and none of the purged camera-off rows"
(cd "$P3" && OMP_NUM_THREADS=2 "$PY" - "$CACHE" <<'PYEOF'
import json, sys
import numpy as np, pandas as pd
z = np.load(sys.argv[1])
meta = json.loads(str(z["meta"]))
assert meta.get("people") == ["brady", "watson"], meta.get("people")
assert set(np.unique(z["person"]).tolist()) <= {0, 1}
rec = pd.read_csv("private/faces/camera_off.csv")
people = np.array(meta["people"])
have = set(zip(z["class_id"].tolist(), people[z["person"]].tolist(), np.round(z["t_s"], 3).tolist()))
bad = sum((int(c), p, round(float(t), 3)) in have for c, p, t in zip(rec["class_id"], rec["person"], rec["t_s"]))
whole = {(p, int(c)) for p, c in zip(rec.loc[rec["whole_class"], "person"], rec.loc[rec["whole_class"], "class_id"])}
bad += sum((p, int(c)) in whole for p, c in zip(people[z["person"]], z["class_id"]))
assert bad == 0, f"{bad} purged rows are in the cache: rebuild it first"
print(f"ok: {len(z['person'])} images of the two people, 0 purged rows, split pinned: {meta.get('split_pinned_from') is not None}")
PYEOF
)

for c in ${EXTRA_CACHES[@]+"${EXTRA_CACHES[@]}"}; do
  (cd "$P3" && OMP_NUM_THREADS=2 "$PY" -c "
import json, sys, numpy as np
z = np.load(sys.argv[1]); m = json.loads(str(z['meta']))
assert m.get('people') == ['brady', 'watson'] and set(np.unique(z['person']).tolist()) <= {0, 1}
print('ok:', sys.argv[1].split('/')[-1], len(z['person']), 'images of the two people')" "$c")
done

# the latent rung (faces/ae/latent.py): the cache's 160 px main-stage frames, listed by the
# manifest (faces.ae.latent manifest), and the lip-synced frames (faces.ae.latent lipsync-prep)
MAN="$P3/private/faces/ae_data/stage96_manifest.csv"
LIP="$P3/private/faces/ae_data/lipsync_frames.npz"
if [ -f "$MAN" ]; then
  (cd "$P3" && OMP_NUM_THREADS=2 "$PY" -c "
import sys, pandas as pd
m = pd.read_csv(sys.argv[1])
assert set(m['person']) <= {'brady', 'watson'}, set(m['person'])
print('ok: manifest of', len(m), 'main-stage frames of the two people')" "$MAN")
fi

echo "== stage: caches, detector, code"
ln "$CACHE" "$STAGE/data/faces48.npz" 2>/dev/null || cp "$CACHE" "$STAGE/data/faces48.npz"
for c in ${EXTRA_CACHES[@]+"${EXTRA_CACHES[@]}"}; do ln "$c" "$STAGE/data/" 2>/dev/null || cp "$c" "$STAGE/data/"; done
[ -f "$MAN" ] && cp "$MAN" "$STAGE/data/"
[ -f "$LIP" ] && cp "$LIP" "$STAGE/data/"
[ -f "$YUNET" ] && cp "$YUNET" "$STAGE/models/"
cp "$P3/faces/__init__.py" "$P3/faces/camera_off.py" "$STAGE/code/faces/"
rsync -a --exclude '__pycache__' --exclude '*.pyc' "$AE/" "$STAGE/code/faces/ae/"
(cd "$STAGE" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 shasum -a 256 > SHA256SUMS)

echo "== rsync on the pod (some images lack it)"
$SSH "$HOST" 'command -v rsync >/dev/null 2>&1 || { S=""; [ "$(id -u)" -ne 0 ] && S=sudo; \
  $S apt-get update -qq >/dev/null && $S env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq rsync >/dev/null; }'
$SSH "$HOST" 'mkdir -p p3a/runs p3a/eval'
rsync -azL --delete --exclude 'venv/' --exclude 'runs*/' --exclude 'eval*/' --exclude RUNNING \
  --exclude 'stage_frames/' --exclude 'latent/' --exclude 'latent_runs/' --exclude 'latent_eval/' \
  -e "$SSH" "$STAGE/" "$HOST:p3a/"
$SSH "$HOST" 'cd p3a && sha256sum --quiet -c SHA256SUMS && echo "all $(wc -l < SHA256SUMS) files arrived whole"'
if [ -f "$MAN" ]; then
  echo "== main-stage frames for the latent rung (the manifest's files only)"
  LIST="$(mktemp)"; SUMS="$(mktemp)"
  tail -n +2 "$MAN" | cut -d, -f2 | sort -u > "$LIST"
  (cd "$P3/private/faces_stage_dense" && tr '\n' '\0' < "$LIST" | xargs -0 shasum -a 256 > "$SUMS")
  rsync -az --files-from="$LIST" -e "$SSH" "$P3/private/faces_stage_dense/" "$HOST:p3a/stage_frames/"
  rsync -az -e "$SSH" "$SUMS" "$HOST:p3a/stage_frames/SHA256SUMS"
  $SSH "$HOST" 'cd p3a/stage_frames && sha256sum --quiet -c SHA256SUMS && echo "all $(wc -l < SHA256SUMS) frames arrived whole"'
  rm -f "$LIST" "$SUMS"
fi
echo "done. Next, once per pod:   ssh -p $PORT $HOST 'bash ~/p3a/code/faces/ae/pod/setup.sh'"
echo "then:  ssh -p $PORT $HOST   tmux new -s p3a   bash ~/p3a/code/faces/ae/pod/run.sh"
