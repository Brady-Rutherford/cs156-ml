#!/usr/bin/env bash
# On the POD: system tools, uv, the lip-sync repos at pinned commits, three Python environments
# from resolved lock files (talk/pod/locks/*.txt) and the pinned public weights, all under ~/p3t.
#   bash ~/p3t/code/talk/pod/setup.sh resolve     # 1 min: resolve every environment, install nothing,
#                                                 # print every conflict at once
#   bash ~/p3t/code/talk/pod/setup.sh             # install (re-runnable: finished parts are skipped)
#   ENVS="latentsync restore" bash .../setup.sh   # some environments only (default: all three)
#
# Environments (all EXTERNAL pretrained models, labelled as such in every output):
#   latentsync  LatentSync 1.6: python 3.10, torch 2.5.1+cu121, the repo's requirements with
#               mediapipe 0.10.11 -> 0.10.21 (PyPI no longer has <= 0.10.14)          >= 18 GB GPU
#   restore     GFPGAN 1.4 + Real-ESRGAN x2: python 3.10, torch 2.5.1+cu121            ~2-4 GB GPU
#   musetalk    MuseTalk 1.5: python 3.10, torch 2.0.1+cu118, mmcv 2.0.1 (OpenMMLab wheel),
#               mmpose 1.1.0 without chumpy (SMPL body models only; not used here)    < 8 GB GPU
# The locks were resolved with uv for python 3.10 on x86_64-manylinux_2_28 (see each .txt's
# header); cu118 / cu121 wheels run on the pod's driver (595, CUDA 13.2), H100 = sm_90.
# Each environment is installed and checked on its own: a failure is reported and setup goes
# on to the next; a finished one is marked envs/<env>/.ok and skipped next time; a partial one
# is deleted and rebuilt. Downloads: ~9 GB of wheels, ~10 GB of weights.
set -uo pipefail
MODE="${1:-install}"
export P3T_ONLINE=1
source "$(dirname "$0")/env.sh"
SUDO=""; [ "$(id -u)" -ne 0 ] && SUDO="sudo"
LOCKS="$P3T/code/talk/pod/locks"
ENVS="${ENVS:-latentsync restore musetalk}"
TORCH118="https://download.pytorch.org/whl/cu118"
TORCH121="https://download.pytorch.org/whl/cu121"
MMCV="https://download.openmmlab.com/mmcv/dist/cu118/torch2.0/index.html"
declare -A RESULT
pin() { (cd "$P3T/code" && "$P3T/bin/uv" run -q --no-project --python 3.12 python -m talk.pins get "$1"); }

if [ ! -x "$P3T/bin/uv" ]; then
  echo "== uv"; curl -LsSf https://astral.sh/uv/install.sh | sh || { echo "!! uv install failed"; exit 1; }
fi
uv --version

idx() {  # the extra indexes of an environment
  case "$1" in
    latentsync|restore) echo "--extra-index-url $TORCH121" ;;
    musetalk) echo "--extra-index-url $TORCH118 -f $MMCV" ;;
  esac
}
ovr() { [ "$1" = musetalk ] && echo "--override $LOCKS/musetalk.override"; }

if [ "$MODE" = resolve ]; then
  rc=0
  for e in $ENVS; do
    echo "== resolve $e (python 3.10, this pod's platform)"
    # shellcheck disable=SC2046
    if uv pip compile "$LOCKS/$e.in" $(ovr "$e") $(idx "$e") --index-strategy unsafe-best-match \
         --python-version 3.10 --quiet -o "$P3T/tmp/resolved_$e.txt"; then
      if diff -q <(grep -E '^[a-z0-9]' "$LOCKS/$e.txt" | sort) <(grep -E '^[a-z0-9]' "$P3T/tmp/resolved_$e.txt" | sort) >/dev/null; then
        echo "ok: $e resolves to exactly the shipped lock"
      else
        echo "ok: $e resolves; differences from the shipped lock (lock is what gets installed):"
        diff <(grep -E '^[a-z0-9]' "$LOCKS/$e.txt" | sort) <(grep -E '^[a-z0-9]' "$P3T/tmp/resolved_$e.txt" | sort) | head -20
      fi
    else
      echo "!! $e does not resolve (lines above)"; rc=1
    fi
  done
  exit $rc
fi

echo "== GPU"
nvidia-smi --query-gpu=index,name,memory.used,memory.total,driver_version --format=csv,noheader
echo "== system packages"
$SUDO apt-get update -y -qq && $SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq ffmpeg git libgl1 \
  libglib2.0-0 fonts-dejavu-core build-essential rsync tmux curl unzip ca-certificates util-linux >/dev/null \
  || echo "!! apt-get failed (continuing; ffmpeg, git and build-essential are needed)"

clone() {  # $1 url, $2 commit, $3 dir
  [ -d "$3/.git" ] || git clone -q "$1" "$3" || return 1
  git -C "$3" fetch -q origin "$2" 2>/dev/null || true
  git -C "$3" checkout -q "$2" || return 1
  echo "$3 at $(git -C "$3" rev-parse HEAD)"
}
hf() {  # $1 python, $2 repo, $3 revision (main = latest), $4 local dir, rest: files
  local py="$1" repo="$2" rev="$3" dir="$4"; shift 4
  "$py" - "$repo" "$rev" "$dir" "$@" <<'PY'
import sys
from huggingface_hub import hf_hub_download, snapshot_download
repo, rev, d, files = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
rev = None if rev in ("", "main") else rev
for f in files:
    print(hf_hub_download(repo, f, revision=rev, local_dir=d))
if not files:
    print(snapshot_download(repo, revision=rev, local_dir=d))
PY
}
mkenv() {  # $1 env: a fresh venv unless finished; installs the lock
  local e="$1" E="$P3T/envs/$1"
  if [ -f "$E/.ok" ]; then echo "$e: installed earlier, skipped"; return 2; fi
  rm -rf "$E"
  uv venv -q "$E" --python 3.10 --seed || return 1
  # musetalk: the lock is complete without chumpy (overridden away); --no-deps stops uv from
  # re-resolving mmpose's own requirements, which would pull chumpy back in
  # shellcheck disable=SC2046
  uv pip install -q --python "$E/bin/python" -r "$LOCKS/$e.txt" $(idx "$e") --index-strategy unsafe-best-match \
    $([ "$e" = musetalk ] && echo --no-deps)
}

setup_latentsync() {
  local E="$P3T/envs/latentsync" LS="$P3T/repos/LatentSync"
  clone "$(pin latentsync_git)" "$(pin latentsync_commit)" "$LS" || return 1
  mkenv latentsync; local r=$?
  if [ $r = 1 ]; then          # insightface builds from source: retry with Cython and numpy present
    echo "latentsync: retrying the install with insightface built without isolation"
    uv pip install -q --python "$E/bin/python" cython "numpy==1.26.4" setuptools wheel || return 1
    # shellcheck disable=SC2046
    uv pip install -q --python "$E/bin/python" -r "$LOCKS/latentsync.txt" $(idx latentsync) \
      --index-strategy unsafe-best-match --no-build-isolation-package insightface || return 1
  elif [ $r = 2 ]; then return 0; fi
  "$E/bin/python" -c "import torch, diffusers, insightface, mediapipe; print('latentsync: torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_arch_list())" || return 1
  # shellcheck disable=SC2046
  hf "$E/bin/python" "$(pin latentsync_hf)" "$(pin latentsync_hf_rev)" "$LS/checkpoints" $(pin latentsync_files) || return 1
  # the VAE is loaded by name from the HF cache, offline: fetch the pinned revision, point "main" at it
  "$E/bin/python" - "$(pin sd_vae_hf)" "$(pin sd_vae_rev)" <<'PY' || return 1
import os, sys
from pathlib import Path
from huggingface_hub import snapshot_download
repo, rev = sys.argv[1], sys.argv[2]
p = Path(snapshot_download(repo, revision=rev))
ref = Path(os.environ["HF_HOME"]) / "hub" / ("models--" + repo.replace("/", "--")) / "refs" / "main"
ref.parent.mkdir(parents=True, exist_ok=True)
ref.write_text(rev)
print("vae at", p)
PY
  (cd "$LS" && "$E/bin/python" -c "
from insightface.app import FaceAnalysis
FaceAnalysis(name='buffalo_l', root='checkpoints/auxiliary', providers=['CPUExecutionProvider'])
print('buffalo_l ready')") || return 1
  touch "$E/.ok"
}

setup_restore() {
  local E="$P3T/envs/restore" W="$P3T/models/restore"
  mkenv restore; local r=$?
  [ $r = 1 ] && return 1
  if [ $r = 0 ]; then
    local deg
    deg="$("$E/bin/python" -c 'import importlib.util as u; print(u.find_spec("basicsr").submodule_search_locations[0])')/data/degradations.py"
    sed -i 's/torchvision.transforms.functional_tensor/torchvision.transforms.functional/' "$deg" || return 1
  fi
  mkdir -p "$W"
  [ -s "$W/GFPGANv1.4.pth" ] || curl -sSfL -o "$W/GFPGANv1.4.pth" "$(pin gfpgan_url)" || return 1
  [ -s "$W/RealESRGAN_x2plus.pth" ] || curl -sSfL -o "$W/RealESRGAN_x2plus.pth" "$(pin realesrgan_x2_url)" || return 1
  (cd "$W" && "$E/bin/python" - <<'PY'
import os, pathlib, sys
import numpy as np
sys.path.insert(0, os.environ["P3T"] + "/code/talk/pod")
from lipsync_run import Restorer
r = Restorer(pathlib.Path(os.environ["P3T"]), 2)        # downloads facexlib's helper weights once
out, n = r((np.random.default_rng(0).random((128, 128, 3)) * 255).astype(np.uint8))
print("restorer ready", out.shape)
PY
  ) || return 1
  touch "$E/.ok"
}

setup_musetalk() {
  local E="$P3T/envs/musetalk" MT="$P3T/repos/MuseTalk"
  clone "$(pin musetalk_git)" "$(pin musetalk_commit)" "$MT" || return 1
  mkenv musetalk; local r=$?
  [ $r = 1 ] && return 1
  "$E/bin/python" -c "import torch, mmcv, mmcv.ops, mmpose; print('musetalk: torch', torch.__version__, torch.cuda.get_arch_list())" || return 1
  local M="$MT/models"; mkdir -p "$M/musetalkV15" "$M/sd-vae" "$M/whisper" "$M/dwpose" "$M/face-parse-bisent"
  hf "$E/bin/python" "$(pin musetalk_hf)" "$(pin musetalk_hf_rev)" "$M" musetalkV15/unet.pth musetalkV15/musetalk.json || return 1
  hf "$E/bin/python" "$(pin sd_vae_hf)" "$(pin sd_vae_rev)" "$M/sd-vae" config.json diffusion_pytorch_model.bin || return 1
  hf "$E/bin/python" "$(pin whisper_tiny_hf)" main "$M/whisper" config.json pytorch_model.bin preprocessor_config.json || return 1
  hf "$E/bin/python" "$(pin dwpose_hf)" main "$M/dwpose" "$(pin dwpose_file)" || return 1
  hf "$E/bin/python" "$(pin face_parse_hf)" main "$P3T/tmp/fp" "$(pin face_parse_file)" || return 1
  cp "$P3T/tmp/fp/$(pin face_parse_file)" "$M/face-parse-bisent/79999_iter.pth" || return 1
  [ -s "$M/face-parse-bisent/resnet18-5c106cde.pth" ] || curl -sSfL -o "$M/face-parse-bisent/resnet18-5c106cde.pth" "$(pin resnet18_url)" || return 1
  local S="$MT/musetalk/utils/face_detection/detection/sfd"; mkdir -p "$S"
  [ -s "$S/s3fd.pth" ] || curl -sSfL -o "$S/s3fd.pth" "$(pin s3fd_url)" || return 1
  touch "$E/.ok"
}

for e in $ENVS; do
  echo; echo "== $e"
  if "setup_$e"; then RESULT[$e]=ok; else RESULT[$e]=FAILED; echo "!! $e failed (lines above); continuing"; fi
done

echo; echo "== records"
for e in latentsync restore musetalk; do
  [ -f "$P3T/envs/$e/.ok" ] && uv pip freeze --python "$P3T/envs/$e/bin/python" > "$P3T/out/env_$e.txt"
done
find "$P3T/repos" "$P3T/models" -type f \( -name '*.pt' -o -name '*.pth' -o -name '*.bin' -o -name '*.safetensors' -o -name '*.onnx' \) \
  -size +1M -exec sha256sum {} + 2>/dev/null | sed "s#$P3T/##" > "$P3T/out/weights_sha256.txt"
du -sh "$P3T" 2>/dev/null; df -h "$HOME" | awk 'NR==2{print $4" free on the pod disk"}'
echo; echo "== summary"
fail=0
for e in $ENVS; do echo "  $e: ${RESULT[$e]}"; [ "${RESULT[$e]}" = ok ] || fail=1; done
[ $fail = 0 ] && echo "done. Next: GPU=1 LOCK=0 bash ~/p3t/code/talk/pod/run.sh check" || \
  echo "some environments failed: send the lines above; rerun setup.sh after a fix (finished ones are skipped)"
exit $fail
