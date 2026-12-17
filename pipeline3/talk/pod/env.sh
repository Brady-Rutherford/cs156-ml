# Sourced by setup.sh and run.sh on the POD. Everything of this job lives under ~/p3t (uv,
# Python, caches, repos, weights, outputs), so it shares a pod with the other jobs cleanly and
# wipe.sh removes all of it. Public weights only: any Hugging Face token is dropped.
export P3T="${P3T:-$HOME/p3t}"
export PATH="$P3T/bin:$PATH"
export UV_INSTALL_DIR="$P3T/bin" UV_NO_MODIFY_PATH=1
export UV_CACHE_DIR="$P3T/cache/uv" UV_PYTHON_INSTALL_DIR="$P3T/python"
export HF_HOME="$P3T/cache/hf" HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1
# Offline after setup: only setup.sh sets P3T_ONLINE=1 for its downloads.
if [ "${P3T_ONLINE:-0}" = 1 ]; then
  export HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_DATASETS_OFFLINE=0
else
  export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
fi
export GRADIO_ANALYTICS_ENABLED=False DO_NOT_TRACK=1 WANDB_MODE=disabled WANDB_DISABLED=true
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
export TORCH_HOME="$P3T/cache/torch" XDG_CACHE_HOME="$P3T/cache" TMPDIR="$P3T/tmp"
export PYTHONPATH="$P3T/code${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p "$P3T/bin" "$P3T/cache" "$P3T/tmp" "$P3T/envs" "$P3T/repos" "$P3T/models" "$P3T/data" \
         "$P3T/work" "$P3T/out" "$P3T/logs"
