#!/bin/bash
# On the Mac: bring the small result files of the pod's hand-raise runs back and check them.
#   bash pipeline2/cv_pod/pull.sh root@HOST PORT [TAG ...]      (default tags: bge-small bge-large bge-large-adapted)
# Pulled into pipeline1/data/results/cv5/pod/ (gitignored): per tag metrics.json, oof_scores.parquet,
# outer_folds.csv, fold_*.pkl, the features comparison and logs; and each encoder's adaptation.json.
# Never pulled: tables, embeddings, features arrays, encoder weights.
set -uo pipefail
HOST=$1; PORT=$2; shift 2
TAGS=("$@"); [ ${#TAGS[@]} -eq 0 ] && TAGS=(bge-small bge-large bge-large-adapted)
REPO=$(cd "$(dirname "$0")/../.." && pwd)
DST=$REPO/pipeline1/data/results/cv5/pod
R=oncue-cv/cs156-ml/pipeline1/data
SSH="ssh -p $PORT -o BatchMode=yes"
mkdir -p "$DST/logs" "$DST/encoders"
for t in "${TAGS[@]}"; do
  mkdir -p "$DST/$t"
  rsync -a -e "$SSH" --include='metrics.json' --include='oof_scores.parquet' --include='outer_folds.csv' \
    --include='fold_*.pkl' --include='protocol.txt' --exclude='*' "$HOST:$R/results/cv5/$t/" "$DST/$t/" 2>&1 | grep -v -E "^Welcome|^Have fun|^AI agents"
  rsync -a -e "$SSH" "$HOST:$R/work_$t/compare.csv" "$DST/$t/features_vs_mac.csv" 2>/dev/null | grep -v -E "^Welcome|^Have fun|^AI agents"
done
rsync -a -e "$SSH" --include='*/' --include='adaptation.json' --include='README.md' --exclude='*' "$HOST:oncue-cv/encoders/" "$DST/encoders/" 2>/dev/null | grep -v -E "^Welcome|^Have fun|^AI agents"
rsync -a -e "$SSH" --include='*.log' --exclude='*' "$HOST:oncue-cv/logs/" "$DST/logs/" 2>&1 | grep -v -E "^Welcome|^Have fun|^AI agents"
# checksums: every pulled result file against the pod's copy
bad=0
for t in "${TAGS[@]}"; do
  for f in "$DST/$t"/*.json "$DST/$t"/*.parquet "$DST/$t"/*.pkl; do
    [ -f "$f" ] || continue
    b=$(basename "$f")
    here=$(shasum -a 256 "$f" | cut -d' ' -f1)
    there=$($SSH "$HOST" "sha256sum ~/$R/results/cv5/$t/$b" 2>/dev/null | grep -E "^[0-9a-f]{64} " | cut -d' ' -f1)
    if [ "$here" = "$there" ]; then echo "ok   $t/$b"; else echo "DIFF $t/$b"; bad=1; fi
  done
done
[ $bad = 0 ] && echo "all pulled files match the pod" || echo "!! some files differ: pull again before wiping the pod"
