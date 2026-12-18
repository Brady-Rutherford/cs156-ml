#!/usr/bin/env bash
# On the POD, once, after push.sh: a small environment in ~/p3a/venv and a CPU self-test.
#   bash ~/p3a/code/faces/ae/pod/setup.sh
# Versions are the Mac's (pinned). torch 2.14 wheels are built for CUDA 13: driver >= 580.
# The tests run on the CPU on invented images (no real face), about a minute.
set -euo pipefail
A="${P3A:-$HOME/p3a}"
UV="${UV:-$(command -v uv || echo "$HOME/p3t/bin/uv")}"
[ -x "$UV" ] || { echo "!! no uv (set UV=/path/to/uv)"; exit 1; }
DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
if [ -z "$DRIVER" ] || [ "${DRIVER%%.*}" -lt 580 ]; then
  echo "!! driver '${DRIVER:-none}' is too old for torch 2.14 (CUDA 13), or no GPU"; exit 1
fi
echo "driver $DRIVER ok"
command -v flock >/dev/null 2>&1 || echo "note: no flock here; GPU jobs will not wait for each other"
[ -x "$A/venv/bin/python" ] || "$UV" venv "$A/venv" --python 3.12
"$UV" pip install --python "$A/venv/bin/python" \
  "torch==2.14.1" "numpy==2.5.3" "scipy==1.18.1" "scikit-learn==1.9.0" "pandas==3.0.5" \
  "matplotlib==3.11.1" "opencv-python-headless==5.0.0.93" "pytest==9.1.1" "pyarrow==26.0.0"
"$A/venv/bin/python" -c "import torch; assert torch.cuda.is_available(), 'no GPU visible to torch'; \
print('torch', torch.__version__, '|', torch.cuda.device_count(), 'x', torch.cuda.get_device_name(0))"
echo "== self-test on the CPU (invented images)"
(cd "$A/code" && CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=4 MPLBACKEND=Agg \
  "$A/venv/bin/python" -m pytest faces/ae/tests -q -p no:cacheprovider)
nvidia-smi --query-gpu=index,name,memory.used,memory.total --format=csv,noheader
echo "$(nproc) cores, $(free -g | awk '/Mem:/{print $2}') GB RAM, $(df -h "$HOME" | awk 'NR==2{print $4}') disk free"
echo "setup done. Next: tmux new -s p3a, then: bash ~/p3a/code/faces/ae/pod/run.sh"
