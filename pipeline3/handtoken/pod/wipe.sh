#!/usr/bin/env bash
# On the POD, at the very end and only after pull.sh said everything arrived: remove the
# hand-token files. The public base model in the Hugging Face cache is left for other jobs.
set -euo pipefail
rm -rf "$HOME/p3" "$HOME/p3.log" "$HOME/p3-run.log"
echo "hand-token files removed"
