#!/usr/bin/env bash
# On the POD, once: system tools, uv, three Python environments and the pinned public weights.
#   bash ~/p3v/code/voices/pod/setup.sh
#
# Three environments under ~/p3v/envs, because the two cloning packages pin different
# transformers versions (qwen-tts pins 4.57.3; voxcpm takes any >= 4.36):
#   voxcpm   VoxCPM2 (voxcpm 2.0.3)          ~8 GB of GPU memory when running
#   qwen     Qwen3-TTS 1.7B Base (qwen-tts 0.1.1)   ~6-8 GB (estimate; weights 3.9 GB in bf16)
#   eval     Whisper large-v3 + two speaker-verification models   ~5 GB (estimate)
# All three on torch 2.8.0 with CUDA 12.8 wheels (driver >= 570; Ampere, Hopper and Blackwell).
# Weights (~14 GB) come from the Hugging Face hub at pinned revisions, without a token.
# Everything, including uv, Python and the caches, stays under ~/p3v (see env.sh). Disk: ~40 GB.
set -euo pipefail
export P3V_ONLINE=1                      # downloads happen here only
source "$(dirname "$0")/env.sh"
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"

echo "== GPU and driver (CUDA 12.8 wheels need driver >= 570)"
DRIVER="$( (nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null || true) | head -1)"
if [ -z "$DRIVER" ] || [ "${DRIVER%%.*}" -lt 570 ]; then
  echo "!! driver '${DRIVER:-none}' is too old or no GPU is visible: torch 2.8 (cu128) could not use it."; exit 1
fi
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader

echo "== system packages (ffmpeg libraries for torchcodec, sox for qwen-tts, libsndfile)"
$SUDO apt-get update -y -qq
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg sox libsndfile1 tmux rsync curl ca-certificates >/dev/null

echo "== uv (into ~/p3v/bin)"
command -v "$P3V/bin/uv" >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version

cd "$P3V/code"
pins() { uv run --no-project --python 3.12 python -m voices.pins "$@"; }
PYV="$(pins python)"; TORCH="$(pins torch)"; INDEX="$(pins index)"

ENVS="${ENVS:-voxcpm qwen eval}"        # ENVS="voxcpm eval" is all the debate (run.sh speak) needs
for ENV in $ENVS; do
  E="$P3V/envs/$ENV"
  echo "== environment $ENV"
  [ -x "$E/bin/python" ] || uv venv -q "$E" --python "$PYV"
  # torch first from the CUDA 12.8 index, then the rest from PyPI with torch held at that version
  # shellcheck disable=SC2086
  uv pip install -q --python "$E/bin/python" --index-url "$INDEX" $TORCH
  # shellcheck disable=SC2086
  uv pip install -q --python "$E/bin/python" $(pins pip "$ENV") $TORCH
  "$E/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'gpu', torch.cuda.is_available())"
  uv pip freeze --python "$E/bin/python" > "$P3V/out/env_$ENV.txt"
done

has_env() { [[ " $ENVS " == *" $1 "* ]]; }
echo "== imports and weights at pinned revisions (no token)"
if has_env voxcpm; then
  "$P3V/envs/voxcpm/bin/python" -c "import voxcpm; from torchcodec.decoders import AudioDecoder; print('voxcpm ok')"
  "$P3V/envs/voxcpm/bin/python" -m voices.fetch --root "$P3V" --what voxcpm2
fi
if has_env qwen; then
  "$P3V/envs/qwen/bin/python" -c "import qwen_tts; print('qwen_tts ok')"
  "$P3V/envs/qwen/bin/python" -m voices.fetch --root "$P3V" --what qwen3tts
fi
if has_env eval; then
  "$P3V/envs/eval/bin/python" -c "import transformers; print('transformers', transformers.__version__)"
  "$P3V/envs/eval/bin/python" -m voices.fetch --root "$P3V" --what eval
  "$P3V/envs/eval/bin/python" -c "import sys; sys.path.insert(0, '$P3V/vendor'); import score_similarity; print('speaker scorer ok')"
fi

echo "== disk"
du -sh "$P3V" 2>/dev/null; df -h "$HOME" | awk 'NR==2{print $4" free on the pod disk"}'
echo "done. Next: tmux new -s voices; GPU=0 bash ~/p3v/code/voices/pod/run.sh all"
