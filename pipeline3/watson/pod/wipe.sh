#!/usr/bin/env bash
# On the POD, after pull.sh says the checksums match: delete everything of Watson-GPT's, then
# terminate the pod in the dashboard (that also destroys its disk).
#   bash ~/p3w/watson/pod/wipe.sh            # ~/p3w (data, adapters, models, environment) and the log
#   ALL=1 bash ~/p3w/watson/pod/wipe.sh      # also the Hugging Face and uv caches. Only when no other
#                                            # job on this pod still needs the base model.
set -euo pipefail
rm -rf "$HOME/p3w" "$HOME/p3w.log" 2>/dev/null || true
if [ -n "${ALL:-}" ]; then
  rm -rf "$HOME/.cache/huggingface" "$HOME/.cache/uv" /tmp/tmp* 2>/dev/null || true
fi
history -c 2>/dev/null || true
echo "wiped${ALL:+ (caches too)}. Now terminate the pod in the dashboard."
