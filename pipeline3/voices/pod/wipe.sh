#!/usr/bin/env bash
# On the POD, after pull.sh: delete everything this job put there (~/p3v: clips, transcripts,
# generated audio, weights, environments, caches). Other jobs' folders are not touched.
#   bash ~/p3v/code/voices/pod/wipe.sh
set -euo pipefail
P3V="${P3V:-$HOME/p3v}"
[ -e "$P3V/out/.running" ] && { echo "!! a voices step is still running (see ~/p3v/logs/run.log); not wiping"; exit 1; }
case "$P3V" in "$HOME"/*) ;; *) echo "!! refusing to delete $P3V (not under \$HOME)"; exit 1;; esac
cd "$HOME"
rm -rf "$P3V"
echo "wiped $P3V. If the pod is yours alone, terminate it in the dashboard (that also destroys its disk)."
