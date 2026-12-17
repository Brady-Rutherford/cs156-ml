#!/usr/bin/env bash
# On the POD, once: a small Python environment for the hand token and the public base model.
#   bash ~/p3/handtoken/pod/setup.sh
# Needs one NVIDIA GPU with 80 GB or more and a driver new enough for torch 2.14 (580+).
# No Hugging Face login is needed: the base model is public.
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
BASE="${HT_BASE:-allenai/Olmo-3-1025-7B}"
REV="${HT_REV:-a81bae42db3975be1671e27b9c9a56da1a9f980f}"     # the revision Brady-GPT was trained on
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h "$HOME" | tail -1 | awk '{print "free disk:", $4}'
command -v uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh
command -v flock >/dev/null 2>&1 || echo "note: no flock on this pod; do not run two GPU jobs at once by hand"
[ -x "$HOME/p3/venv/bin/python" ] || uv venv "$HOME/p3/venv" --python 3.12
# the versions Brady-GPT's own environment used on the Mac (ai_lab uv.lock)
uv pip install --python "$HOME/p3/venv/bin/python" \
  "torch==2.14.1" "transformers==5.21.0" "peft==0.21.2" "accelerate==1.15.0" \
  numpy pandas pyarrow scikit-learn huggingface_hub
"$HOME/p3/venv/bin/python" - <<PY
import torch
from huggingface_hub import snapshot_download
assert torch.cuda.is_available(), "no GPU visible to torch"
print("torch", torch.__version__, "|", torch.cuda.get_device_name(0),
      f"| {torch.cuda.get_device_properties(0).total_memory / 2**30:.0f} GB")
path = snapshot_download("$BASE", revision="$REV", allow_patterns=["*.json", "*.safetensors", "*.txt"])
print("base model at", path)
PY
echo "setup done"
