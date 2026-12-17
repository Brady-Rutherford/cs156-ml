#!/usr/bin/env bash
# On the POD, after pull.sh: delete everything this job put there (~/p3t: face sources, WAVs,
# outputs, repos, weights, environments, caches). Other jobs' folders are not touched.
#   bash ~/p3t/code/talk/pod/wipe.sh
set -euo pipefail
P3T="${P3T:-$HOME/p3t}"
[ -e "$P3T/out/.running" ] && { echo "!! a talk step is still running (see ~/p3t/logs/run.log); not wiping"; exit 1; }
case "$P3T" in "$HOME"/*) ;; *) echo "!! refusing to delete $P3T (not under \$HOME)"; exit 1;; esac
cd "$HOME"
rm -rf "$P3T"
echo "wiped $P3T"
