#!/usr/bin/env bash
# On the POD, once, optional: MaskGCT, the third zero-shot model (chosen for accent retention).
#   GPU=0 bash ~/p3v/code/voices/pod/setup_maskgct.sh
#
# Amphion's code at a pinned commit, MaskGCT weights (amphion/MaskGCT, CC-BY-NC-4.0) and
# facebook/w2v-bert-2.0 (MIT) at pinned revisions. Own environment ~/p3v/envs/maskgct: Python 3.10,
# torch 2.5.1 with CUDA 12.4 wheels (they include H100's sm_90; any driver >= 550 runs them,
# including the pod's CUDA 13 driver), Amphion's MaskGCT requirements with torch held by a
# constraints file, and langsegment-backup 0.3.5 (PyPI's LangSegment is now 0.2.0 without the calls
# MaskGCT uses). pyopenjtalk builds from source (cmake + compiler); espeak-ng is needed for g2p.
# Downloads: ~2.5 GB code+env, ~3.5 GB weights (estimate); 10-20 minutes. GPU memory ~8-10 GB (estimate).
# If this fails, nothing else depends on it: leave maskgct out of MODELS.
set -euo pipefail
export P3V_ONLINE=1
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES="${GPU:-0}"
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq espeak-ng build-essential cmake git ffmpeg >/dev/null
cd "$P3V/code"
mp() { uv run --no-project --python 3.12 python -c "from voices import pins; import sys; print($1)"; }
E="$P3V/envs/maskgct"
echo "== environment maskgct (Python $(mp 'pins.MASKGCT["python"]'))"
[ -x "$E/bin/python" ] || uv venv -q "$E" --python "$(mp 'pins.MASKGCT["python"]')"
TORCH="$(mp '" ".join(pins.MASKGCT["torch"])')"
# shellcheck disable=SC2086
uv pip install -q --python "$E/bin/python" --index-url "$(mp 'pins.MASKGCT["torch_index"]')" $TORCH
printf '%s\n' $TORCH > "$P3V/tmp/maskgct_constraints.txt"
echo "== Amphion code and weights (pinned)"
"$P3V/envs/eval/bin/python" -m voices.fetch --root "$P3V" --what maskgct   # git + hub downloads into the shared cache
REQ="$P3V/vendor/Amphion/models/tts/maskgct/requirements.txt"
grep -vE '^(torch|torchaudio|LangSegment|gradio|spaces|black)([=<> ]|$)' "$REQ" > "$P3V/tmp/maskgct_req.txt" || true
uv pip install -q --python "$E/bin/python" -r "$P3V/tmp/maskgct_req.txt" -c "$P3V/tmp/maskgct_constraints.txt"
# shellcheck disable=SC2046
uv pip install -q --python "$E/bin/python" $(mp '" ".join(pins.MASKGCT["extra"])') scipy huggingface_hub -c "$P3V/tmp/maskgct_constraints.txt"
uv pip freeze --python "$E/bin/python" > "$P3V/out/env_maskgct.txt"
echo "== checks: CUDA arch list, LangSegment, Amphion imports (offline)"
"$E/bin/python" -c "import torch; a = torch.cuda.get_arch_list(); print('torch', torch.__version__, a); assert 'sm_90' in a or not torch.cuda.is_available()"
"$E/bin/python" -c "import LangSegment; LangSegment.setfilters(['en']); print('LangSegment ok')"
(cd "$P3V/vendor/Amphion" && HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$E/bin/python" -c "from models.tts.maskgct import maskgct_utils; print('amphion imports ok')")
echo "done. Try: GPU=0 MODELS=maskgct bash ~/p3v/code/voices/pod/run.sh smoke   (then VARIANTS_maskgct=... run.sh variants)"
