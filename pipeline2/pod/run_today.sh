#!/usr/bin/env bash
# On the POD: Pipeline 2's run (3 Dec 2026).
#   bash ~/p2/run_today.sh short    today's run: check, then test, then like
#   bash ~/p2/run_today.sh check    the four models (downloaded if missing), model B's checksum, and
#                                   vLLM against plain Transformers on long prompts
#   bash ~/p2/run_today.sh test     the test jobs. The test set is opened once: run_jobs.py refuses
#                                   a second, different test run
#   bash ~/p2/run_today.sh like     the "like" check on validation, for the four models
#   bash ~/p2/run_today.sh val      (not run today) check, the validation jobs, like
#
# Before this, once: BRADY_GPT_BASE_MODEL=allenai/Olmo-3-1025-7B bash ~/brady-gpt/pod/setup.sh
# (without that variable setup.sh fetches the 1B base instead of the 7B one).
#
# The HF login is needed only for the downloads, and is dropped right after them. So fetch and
# check with the login piped in, then start the rest in the background, where a sleeping Mac
# can't kill it:
#   ssh -p PORT USER@HOST 'HF_TOKEN=$(cat) bash ~/p2/run_today.sh check' < ~/.cache/huggingface/token
#   ssh -p PORT USER@HOST 'setsid nohup bash ~/p2/run_today.sh short </dev/null >>~/p2-run.log 2>&1 &'
#   ssh -p PORT USER@HOST 'tail -f ~/p2.log'      # ends with "short done" or "FAILED"; Ctrl-C only stops watching
# A rerun skips whatever is finished. Then, on the Mac: bash pull.sh HOST PORT.
set -euo pipefail
STAGE="${1:?usage: run_today.sh short|check|test|like|val}"
case "$STAGE" in short|check|test|like|val) ;; *) echo "usage: run_today.sh short|check|test|like|val"; exit 2 ;; esac
P2="$(cd "$(dirname "$0")" && pwd)"
cd "$HOME/brady-gpt"
export PATH="$HOME/.local/bin:$PATH"
export BRADY_GPT_BASE_MODEL="${BRADY_GPT_BASE_MODEL:-allenai/Olmo-3-1025-7B}"
M="$HOME/models"
LOG="$HOME/p2.log"
MODELS="dpobest-B sft-B dpobest-A base"
step() { echo "== $(date +%H:%M:%S) $*" | tee -a "$LOG"; }
mkdir -p "$M" "$P2/out"
RUNNING="$P2/out/$STAGE.running"  # there until the stage ends well; pull.sh reads it
: > "$RUNNING"
trap 'code=$?; [ "$code" -eq 0 ] || step "$STAGE FAILED (exit $code). Fix it and run again: finished work is kept."' EXIT

have() { [ -f "$M/$1/config.json" ] && ls "$M/$1"/*.safetensors >/dev/null 2>&1; }
fetch() {  # $1 folder under ~/models, $2 repo, $3 branch (optional)
  have "$1" && return 0
  : "${HF_TOKEN:?pipe the HF login in: ssh ... 'HF_TOKEN=\$(cat) bash ~/p2/run_today.sh check' < ~/.cache/huggingface/token}"
  step "download $2${3:+ (branch $3)} -> ~/models/$1"
  # shellcheck disable=SC2086
  HF_HUB_OFFLINE=0 uv run hf download "$2" ${3:+--revision "$3"} --exclude "adapters/*" --local-dir "$M/$1" >/dev/null
  have "$1" || { echo "!! $2 did not arrive whole"; exit 1; }
}
snapshot() {
  HF_HUB_OFFLINE=1 uv run python -c "from huggingface_hub import snapshot_download; print(snapshot_download('$BRADY_GPT_BASE_MODEL'))" 2>/dev/null | tail -1
}

models() {
  # B main exactly as pod/run_context_test.sh fetches it, so that script finds it and only checksums it.
  fetch dpobest-B bradyrutherford/minerva-olmo3-7b-B
  fetch sft-B bradyrutherford/minerva-olmo3-7b-B sft
  fetch dpobest-A bradyrutherford/minerva-olmo3-7b-A
  if ! have base; then
    step "the base model: from the HF cache setup.sh filled (downloaded now if it isn't there; it is public)"
    BASE_DIR="$(snapshot || true)"
    if [ -z "$BASE_DIR" ] || ! ls "$BASE_DIR"/*.safetensors >/dev/null 2>&1; then
      uv run python download_model.py "$BRADY_GPT_BASE_MODEL"
      BASE_DIR="$(snapshot)"
    fi
    ln -sfn "$BASE_DIR" "$M/base"
    have base || { echo "!! no base model at $BASE_DIR"; exit 1; }
  fi
}
need_models() { for m in $MODELS; do have "$m" || { echo "!! no ~/models/$m: run 'check' first, with the HF login piped in"; exit 1; }; done; }

crosscheck() {
  local G=data/generations/7b
  if [ -f "$G/context-backend.txt" ] && [ -f "$G/quick/context-test.json" ]; then
    step "vLLM was already checked against plain Transformers here (backend: $(cat "$G/context-backend.txt"))"
  else
    step "checksum of model B, vLLM against plain Transformers on long prompts, and the attention backend"
    LIMIT=5 bash pod/run_context_test.sh
  fi
  rm -f "$P2/out/check.running"  # a marker left by an earlier failed run of this part
}

jobs_of() {  # $1: val | test
  step "$1 jobs$([ "$1" = test ] && echo ' (the test set is opened once)')"
  uv run python "$P2/run_jobs.py" "$1" 2>&1 | tee -a "$LOG"
  rm -f "$P2/out/$1.running"
}

like() {
  for m in $MODELS; do
    [ -f "$P2/out/like_check_$m.json" ] && continue
    step "like check: $m"
    uv run python "$P2/like_check.py" "$M/$m" --out "$P2/out/like_check_$m.json" 2>&1 | tee -a "$LOG"
  done
  rm -f "$P2/out/like.running"
}

case "$STAGE" in
  check) models; unset HF_TOKEN; crosscheck ;;
  test)  unset HF_TOKEN; need_models; jobs_of test ;;
  like)  unset HF_TOKEN; need_models; like ;;
  short) models; unset HF_TOKEN; crosscheck; jobs_of test; like ;;
  val)   models; unset HF_TOKEN; crosscheck; jobs_of val; like ;;
esac
rm -f "$RUNNING"
step "$STAGE done. On the Mac: bash pull.sh HOST PORT"
