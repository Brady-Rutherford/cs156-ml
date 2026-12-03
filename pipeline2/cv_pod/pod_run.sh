#!/bin/bash
# On the pod: rebuild the embedding-dependent tables with one encoder, then cross-validate.
#   pod_run.sh collect _ [SLICES]                       once: which texts the features stage encodes
#   pod_run.sh build TAG MODEL DIM [SLICES] [GPU_GB] [BATCH] [HALF]
#   pod_run.sh adapt FOLD|all [MAX_PAIRS] [GPU_GB] [BATCH]    an encoder adapted to the class text
#   pod_run.sh cv    TAG DIM [THREADS] [PARALLEL_FOLDS] [TABLES_TAG_PATTERN]
# Everything stays under ~/oncue-cv. Logs: ~/oncue-cv/logs/.
set -uo pipefail
BASE=~/oncue-cv
ROOT=$BASE/cs156-ml
PY=$BASE/venv/bin/python
LOG=$BASE/logs
B=$ROOT/pipeline2/cv_pod/pod_build.py
REF=$ROOT/pipeline1/data/ref
export HF_HOME=$BASE/hf HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=$BASE/shim   # shim: two names from Scribe, which is not on the pod
mkdir -p "$LOG"
say() { echo "$(date +%H:%M:%S) $*"; }
# The container has about 31 cores (cgroup quota), not the 256 that nproc reports, and it is shared.
# Every process gets an explicit thread count; the sums are in each command's comment.
threads() { export OMP_NUM_THREADS=$1 MKL_NUM_THREADS=$1 OPENBLAS_NUM_THREADS=$1 NUMEXPR_NUM_THREADS=$1 ONCUE_THREADS=$1; }
threads 1

cmd=$1; TAG=$2
W=$ROOT/pipeline1/data/work_$TAG

if [ "$cmd" = collect ]; then            # pod_run.sh collect _ [SLICES]: once, no GPU
  NS=${3:-10}                           # NS single-threaded processes
  C=$ROOT/pipeline1/data/work_collect
  export ONCUE_EMB=oncue/hash-bow ONCUE_EMB_DIM=32 ONCUE_BUILD_ROOT=$C
  mkdir -p $C; pids=()
  for k in $(seq 0 $((NS-1))); do
    ( ONCUE_WORK_DIR=$C/slices/$k $PY $B collect --slices $NS --slice $k > $LOG/collect_$k.log 2>&1 ) & pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  n=$(ls $C/texts_*.parquet 2>/dev/null | wc -l)
  [ "$n" = "$NS" ] || { say "collect FAILED: $n of $NS slices (see $LOG/collect_*.log)"; exit 1; }
  say "collect done: $NS slices"
elif [ "$cmd" = build ]; then           # pod_run.sh build TAG MODEL DIM [SLICES] [GPU_GB] [BATCH] [HALF]
  MODEL=$3; DIM=$4; NS=${5:-10}; GB=${6:-4}; BATCH=${7:-256}; HALF=${8:-1}    # at most NS cores at a time
  export ONCUE_EMB=$MODEL ONCUE_EMB_DIM=$DIM ONCUE_EMB_BATCH=$BATCH ONCUE_BUILD_ROOT=$W
  [ "$HALF" = 1 ] && export ONCUE_EMB_HALF=1
  say "build $TAG: $MODEL ($DIM), GPU cap $GB GB for the one encoding process, batch $BATCH, half=$HALF, $NS CPU slices"
  ONCUE_WORK_DIR=$W $PY $B prepare || exit 1
  if [ ! -f $W/encoded ]; then
    threads 2
    ONCUE_WORK_DIR=$W ONCUE_EMB_DEVICE=cuda ONCUE_GPU_GB=$GB $PY $B encode && touch $W/encoded || { say "encode FAILED"; exit 1; }
  fi
  say "texts encoded"
  export ONCUE_EMB_DEVICE=cpu CUDA_VISIBLE_DEVICES=      # from here on the vectors come from the cache: no GPU at all
  threads 4
  if [ ! -f $W/tables/frames_emb.npy ]; then
    ONCUE_WORK_DIR=$W $PY $B embed || { say "embed FAILED"; exit 1; }
  fi
  say "frames embedded"
  threads 1
  pids=()
  for k in $(seq 0 $((NS-1))); do
    if [ ! -f $W/slices/$k/done ]; then
      ( ONCUE_WORK_DIR=$W/slices/$k $PY $B features --slices $NS --slice $k > $LOG/features_${TAG}_$k.log 2>&1 && touch $W/slices/$k/done ) &
      pids+=($!)
    fi
  done
  for p in "${pids[@]:-}"; do [ -n "$p" ] && wait $p; done
  for k in $(seq 0 $((NS-1))); do [ -f $W/slices/$k/done ] || { say "slice $k FAILED (see $LOG/features_${TAG}_$k.log)"; exit 1; }; done
  say "features built"
  threads 4
  ONCUE_WORK_DIR=$W $PY $B merge --slices $NS || exit 1
  rm -rf $W/slices                                        # the merged table replaces them (disk)
  ONCUE_WORK_DIR=$W $PY $B vectors || exit 1
  ONCUE_WORK_DIR=$W $PY $B compare || exit 1
  rm -rf $W/cache                                         # 3 GB of vectors nothing reads again (disk)
  touch $W/built
  say "build $TAG done"
elif [ "$cmd" = adapt ]; then           # pod_run.sh adapt FOLD|all [MAX_PAIRS] [GPU_GB] [BATCH]
  FOLD=$TAG; MAXP=${3:-0}; GB=${4:-0}; BS=${5:-128}
  NAME=fold_$FOLD; [ "$FOLD" = all ] && NAME=all_classes
  threads 4
  $PY $ROOT/pipeline2/cv_pod/adapt_encoder.py --frames $ROOT/pipeline1/data/tables_src/frames.parquet \
    --folds $REF/outer_folds.csv --fold $FOLD --out $BASE/encoders/$NAME --max-pairs $MAXP --gpu-gb $GB --batch $BS \
    || { say "adapt $FOLD FAILED"; exit 1; }
  say "adapt $FOLD done"
elif [ "$cmd" = cv ]; then              # pod_run.sh cv TAG DIM [THREADS] [PARALLEL_FOLDS] [PATTERN]: THREADS x PARALLEL cores
  DIM=$3; TH=${4:-6}; PAR=${5:-2}; PAT=${6:-}
  OUT=$ROOT/pipeline1/data/results/cv5/$TAG
  threads $TH
  DEV=""; if [ "${CV_GPU:-0}" = 1 ]; then DEV="--device cuda"; else export CUDA_VISIBLE_DEVICES=; fi   # CPU unless CV_GPU=1
  running=0
  FOLDS=${CV_FOLDS:-0 1 2 3 4}          # CV_FOLDS="0": that fold only, no report
  for k in $FOLDS; do
    [ -f $OUT/fold_$k.pkl ] && continue
    T=$W; [ -n "$PAT" ] && T=$ROOT/pipeline1/data/work_${PAT}$k        # one build per outer fold
    $PY $ROOT/pipeline2/cv_handraise.py run --fold $k --tables $T/tables --vectors $T/vectors \
      --split $REF/split.csv --outer-folds $REF/outer_folds.csv --emb-dim $DIM --tag $TAG --threads $TH $DEV \
      > $LOG/cv_${TAG}_$k.log 2>&1 &
    running=$((running+1))
    if [ $running -ge $PAR ]; then wait -n; running=$((running-1)); fi
  done
  wait
  for k in $FOLDS; do [ -f $OUT/fold_$k.pkl ] || { say "fold $k FAILED (see $LOG/cv_${TAG}_$k.log)"; exit 1; }; done
  [ -n "${CV_FOLDS:-}" ] && { say "cv $TAG folds $FOLDS done"; exit 0; }
  T=$W; [ -n "$PAT" ] && T=$ROOT/pipeline1/data/work_${PAT}0
  $PY $ROOT/pipeline2/cv_handraise.py report --tables $T/tables --split $REF/split.csv \
    --outer-folds $REF/outer_folds.csv --emb-dim $DIM --tag $TAG --threads $TH > $LOG/report_$TAG.log 2>&1 || { say "report FAILED"; exit 1; }
  say "cv $TAG done"
fi
