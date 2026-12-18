#!/usr/bin/env bash
# On the POD, after pull.sh says the checksums match: delete the cache, code, environment, runs.
#   bash ~/p3a/code/faces/ae/pod/wipe.sh
# The GPU lock files are shared with other jobs and stay.
set -euo pipefail
[ -e "$HOME/p3a/RUNNING" ] && { echo "!! run.sh is still running (or ~/p3a/RUNNING is stale): stop it first"; exit 1; }
rm -rf "$HOME/p3a" "$HOME/p3a.log"
echo "wiped ~/p3a (faces cache, code, environment, runs) and ~/p3a.log"
