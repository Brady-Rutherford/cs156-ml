#!/usr/bin/env bash
# On the POD, once, after setup.sh: what VoxCPM2's LoRA fine-tuning needs on top of the voxcpm env.
#   bash ~/p3v/code/voices/pod/setup_ft.sh
# Adds tensorboard (the trainer logs to it) and fetches the official trainer script
# scripts/train_voxcpm_finetune.py at the tag of the pinned package (2.0.3); checks that the wheel
# carries voxcpm.training (else installs the package from the same tag). Downloads: a few MB.
set -euo pipefail
export P3V_ONLINE=1
source "$(dirname "$0")/env.sh"
cd "$P3V/code"
pins() { uv run --no-project --python 3.12 python -m voices.pins "$@"; }
VX="$P3V/envs/voxcpm/bin/python"
[ -x "$VX" ] || { echo "!! run setup.sh first"; exit 1; }
# shellcheck disable=SC2046
uv pip install -q --python "$VX" $(pins ft-extra) $(pins torch)
"$VX" -c "import voxcpm.training, argbind" 2>/dev/null || {
  echo "the voxcpm wheel lacks voxcpm.training: installing the package from tag 2.0.3"
  # shellcheck disable=SC2046
  uv pip install -q --python "$VX" "voxcpm @ git+https://github.com/OpenBMB/VoxCPM@2.0.3" $(pins torch)
}
"$VX" -m voices.fetch --root "$P3V" --what ft
"$VX" -c "import voxcpm.training, argbind, tensorboard; from voxcpm.model.voxcpm import LoRAConfig; print('fine-tuning imports ok')"
uv pip freeze --python "$VX" > "$P3V/out/env_voxcpm_ft.txt"
echo "done. Next: PERSON=watson GPU=0 bash ~/p3v/code/voices/pod/ft.sh prepare   (or PERSON=brady RUN=...)"
