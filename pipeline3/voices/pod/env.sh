# Sourced by setup.sh and run.sh on the POD. Keeps everything of this job under one folder
# (~/p3v: uv, Python, caches, weights, outputs) so it shares a pod with other jobs cleanly and
# wipe.sh removes all of it. Public weights only: any Hugging Face token in the environment is
# dropped for these processes.
export P3V="${P3V:-$HOME/p3v}"
export PATH="$P3V/bin:$PATH"
export UV_INSTALL_DIR="$P3V/bin" UV_NO_MODIFY_PATH=1
export UV_CACHE_DIR="$P3V/cache/uv" UV_PYTHON_INSTALL_DIR="$P3V/python"
export HF_HOME="$P3V/cache/hf" HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
# Nothing phones home after setup: the hub, transformers and datasets stay offline unless a
# setup script sets P3V_ONLINE=1 for its downloads. (NONET=1 in run.sh enforces it at the
# network level.) Gradio/analytics switches for libraries that import gradio.
if [ "${P3V_ONLINE:-0}" = 1 ]; then
  export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_DATASETS_OFFLINE=0
else
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
fi
export GRADIO_ANALYTICS_ENABLED=False DO_NOT_TRACK=1 WANDB_MODE=disabled WANDB_DISABLED=true
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export TORCH_HOME="$P3V/cache/torch" XDG_CACHE_HOME="$P3V/cache" MODELSCOPE_CACHE="$P3V/cache/modelscope"
export TMPDIR="$P3V/tmp"
export PYTHONPATH="$P3V/code${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p "$P3V/bin" "$P3V/cache" "$P3V/tmp" "$P3V/envs" "$P3V/models" "$P3V/out" "$P3V/logs"
