#!/usr/bin/env bash
# On the POD, once, after push.sh: the environment, the base model, and a CPU self-test.
#   bash ~/p3w/watson/pod/setup.sh
#
# The environment is Brady-GPT's training environment, built from its own uv.lock exactly as
# brady-gpt/pod/setup.sh builds it (uv sync --frozen --python 3.12 --extra gpu), here in
# ~/p3w/env/.venv. Left out from that script: the vLLM environment, the retrieval embedder and the
# FlashAttention 3 kernel, which this chain never uses. The base model is public: it is fetched at
# the revision Brady-GPT was trained on into the ordinary Hugging Face cache (shared with any other
# job on this pod that uses the same model), with no token. Then the tests run on the CPU (a tiny
# random model, invented rows, about 2 minutes), so a broken environment shows before any GPU time.
set -euo pipefail
W="${P3W:-$HOME/p3w}"
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN 2>/dev/null || true

echo "== NVIDIA driver: uv.lock's torch 2.14 is built for CUDA 13, which needs driver >= 580"
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
if [ -z "$DRIVER" ] || [ "${DRIVER%%.*}" -lt 580 ]; then
  echo "!! driver '${DRIVER:-none}' is too old (or no GPU): torch could not use this GPU."
  echo "   Terminate this pod and pick an image with a CUDA 13 driver (>= 580)."
  exit 1
fi
echo "driver $DRIVER ok"

echo "== system packages"
$SUDO apt-get update -y -qq
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tmux rsync curl ca-certificates util-linux >/dev/null

echo "== uv"
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

echo "== training environment (Brady-GPT's uv.lock + the gpu extra; Python 3.12)"
[ -f "$W/env/uv.lock" ] || { echo "!! no $W/env/uv.lock: run push.sh first"; exit 1; }
(cd "$W/env" && uv sync --frozen --python 3.12 --extra gpu)
PY="$W/env/.venv/bin/python"
"$PY" -c "import torch, transformers, peft, trl; print('torch', torch.__version__, '| transformers', transformers.__version__, \
'| peft', peft.__version__, '| trl', trl.__version__, '| CUDA', torch.cuda.is_available(), torch.cuda.device_count(), 'GPU(s)')"
uv cache clean >/dev/null 2>&1 || true   # several GB of wheels the environment no longer needs

echo "== base model, public, at the pinned revision (no token)"
HF_HUB_OFFLINE=0 "$PY" - <<'EOF'
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path.home() / "p3w"))
from huggingface_hub import snapshot_download
from watson import wglib
path = Path(snapshot_download(wglib.BASE_MODEL, revision=wglib.BASE_REVISION,
                              ignore_patterns=["*.bin", "*.pth", "*.pt", "*.gguf", "*.msgpack", "*.h5", "original/*"]))
shards = set(json.loads((path / "model.safetensors.index.json").read_text())["weight_map"].values())
missing = [s for s in shards if not (path / s).exists()]
gb = sum((path / s).stat().st_size for s in shards if (path / s).exists()) / 1e9
if missing:
    sys.exit(f"!! base model incomplete: {len(missing)} shards missing")
print(f"{wglib.BASE_MODEL} @ {wglib.BASE_REVISION[:8]}: {len(shards)} shards, {gb:.2f} GB at {path}")
EOF

echo "== self-test on the CPU (invented rows, a tiny model; no GPU, no network)"
cd "$W"
BRADY_GPT_DIR="$W/code/brady-gpt" "$PY" watson/tests/run.py unit
BRADY_GPT_DIR="$W/code/brady-gpt" "$PY" watson/tests/run.py e2e

echo "== GPU and disk"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
echo "$(nproc) cores, $(free -g | awk '/Mem:/{print $2}') GB RAM, $(df -h "$HOME" | awk 'NR==2{print $4}') disk free"
echo "done. Next: tmux new -s p3w, then: bash ~/p3w/watson/pod/run.sh   (STEPS=... to choose; see its header)"
