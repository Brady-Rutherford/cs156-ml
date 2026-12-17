#!/usr/bin/env bash
# On the POD, once, after setup.sh: the accent instrument in its own environment (~/p3v/envs/accent).
#   GPU=0 bash ~/p3v/code/voices/pod/setup_accent.sh        (LOCK=0: skip the shared-card lock)
#
# Vox-Profile's narrow English accent classifier (tiantiaf/whisper-large-v3-narrow-accent, openrail;
# code github.com/tiantiaf0627/vox-profile-release at a pinned commit, RAIL licence, non-commercial).
# Its wrapper loads openai/whisper-large-v3 and a whisper-tiny feature extractor by hub id: they
# are cached at pinned revisions with refs/main pointed at them, so later loads work offline.
# Downloads: about 9.3 GB (the classifier's model.safetensors 6.2 GB, Whisper large-v3's 3.1 GB,
# small files); about 5-15 minutes. Caveat from its model card: TTS audio leans towards the
# "Germanic" class, so clones are judged against real clips scored the same way, never alone.
# Its environment pins transformers 4.46.3 / huggingface-hub 0.31.4 (what the wrapper was written
# for) on torch 2.8.0 (CUDA 12.8). GPU memory when running: ~4-7 GB (estimate).
set -euo pipefail
export P3V_ONLINE=1                      # downloads happen here only
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
cd "$P3V/code"
command -v git >/dev/null || { S=""; [ "$(id -u)" -ne 0 ] && S=sudo; $S apt-get install -y -qq git >/dev/null; }
pins() { uv run --no-project --python 3.12 python -m voices.pins "$@"; }
E="$P3V/envs/accent"
echo "== environment accent"
[ -x "$E/bin/python" ] || uv venv -q "$E" --python "$(pins python)"
# shellcheck disable=SC2046
uv pip install -q --python "$E/bin/python" --index-url "$(pins index)" $(pins torch)
# shellcheck disable=SC2046
uv pip install -q --python "$E/bin/python" $(pins pip accent) $(pins torch)
uv pip freeze --python "$E/bin/python" > "$P3V/out/env_accent.txt"
echo "== Vox-Profile code and weights (pinned)"
"$E/bin/python" -m voices.fetch --root "$P3V" --what accent
echo "== load test, offline, on GPU $CUDA_VISIBLE_DEVICES"
LOCKCMD=(flock "$HOME/.gpu-$CUDA_VISIBLE_DEVICES.lock"); [ "${LOCK:-1}" = 0 ] && LOCKCMD=()
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "${LOCKCMD[@]+"${LOCKCMD[@]}"}" "$E/bin/python" - <<'PY'
import numpy as np
from pathlib import Path
import os
from voices import checks
m = checks.load_accent(Path(os.environ["P3V"]), "cuda")
p, e = m(np.random.default_rng(0).standard_normal(16000 * 5).astype("float32") * 0.01)
print("accent model ok:", len(p), "classes, embedding", e.shape, "sum", round(float(p.sum()), 3))
PY
du -sh "$P3V/cache/hf" "$P3V/vendor/vox-profile" 2>/dev/null
echo "done. Next: GPU=0 bash ~/p3v/code/voices/pod/run.sh stage1"
