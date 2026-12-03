#!/usr/bin/env bash
# On the MAC: send today's code and job files to the pod.
#   STAGE=test bash push.sh user@HOST [PORT] [SSH_KEY]   # today's short run: the test jobs
#   bash push.sh user@HOST [PORT] [SSH_KEY]              # the validation stage (not run today)
#
# 1. Brady-GPT's own push (CONTEXT_ONLY=1 CODE=mac): its privacy gate must find 0 definite name
#    hits in data/sft, data/sft_classmates and data/context, or nothing leaves the Mac. It sends
#    this Mac's Brady-GPT code (with the vllm_sample.py patch) and the validation data the
#    vLLM-vs-Transformers check reads.
# 2. This folder's scripts to ~/p2, and the stage's job files to ~/p2/jobs. The jobs hold token
#    ids of the same masked text that gate just scanned (train, validation and test rows, and the
#    class so far); the .meta.json files stay here.
# Never sent: raw CS156 data, the Forum cookie, any .env file, checkpoints.
set -euo pipefail
HOST="${1:?usage: push.sh user@host [port] [ssh_key]}"
PORT="${2:-22}"
KEY="${3:-}"
STAGE="${STAGE:-val}"
SSH="ssh -p $PORT -o StrictHostKeyChecking=accept-new${KEY:+ -i $KEY}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BG="${BRADY_GPT_DIR:-$HOME/ai_lab/experiments/brady-gpt}"
JOBS="${P2_WORK:-$HERE/../private/pod}/jobs"

[ -f "$JOBS/$STAGE.manifest.json" ] || { echo "!! no $STAGE jobs in $JOBS: run build_jobs.py $STAGE first"; exit 1; }

echo "== Brady-GPT code and validation data, through its privacy gate"
CONTEXT_ONLY=1 CODE=mac bash "$BG/pod/push.sh" "$HOST" "$PORT" ${KEY:+"$KEY"}

echo "== pipeline2 scripts -> ~/p2, $STAGE jobs -> ~/p2/jobs"
$SSH "$HOST" 'mkdir -p p2/jobs p2/out'
rsync -az --exclude '__pycache__' --exclude '*.pyc' -e "$SSH" "$HERE/" "$HOST:p2/"
rsync -az --include "$STAGE.manifest.json" --include "${STAGE}_*.json.gz" --exclude '*' -e "$SSH" "$JOBS/" "$HOST:p2/jobs/"
$SSH "$HOST" "ls p2/jobs | grep -c '^$STAGE' | xargs echo 'job files on the pod:'"
echo "done. Next, once per pod:"
echo "  ssh -p $PORT $HOST 'BRADY_GPT_BASE_MODEL=allenai/Olmo-3-1025-7B bash ~/brady-gpt/pod/setup.sh'"
echo "  ssh -p $PORT $HOST 'HF_TOKEN=\$(cat) bash ~/p2/run_today.sh check' < ~/.cache/huggingface/token"
if [ "$STAGE" = test ]; then
  echo "then: ssh -p $PORT $HOST 'setsid nohup bash ~/p2/run_today.sh short </dev/null >>~/p2-run.log 2>&1 &'"
else
  echo "then: ssh -p $PORT $HOST 'setsid nohup bash ~/p2/run_today.sh val </dev/null >>~/p2-run.log 2>&1 &'"
fi
