#!/usr/bin/env bash
# Smoke test for the 2x24GB profile: env check -> start server -> wait -> short bench.
#
#   bash scripts/smoke_24g.sh [dflash2|dmtp|mtp|none]
#
# Logs: /tmp/sglang_24g_<mode>.log
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
export PATH="$PWD/.venv/bin:$PATH"
export CUDA_HOME="${CUDA_HOME:-/home/huyuan/learninfra/cuda13home}"

MODE="${1:-dflash2}"
PORT="${PORT:-30000}"
LOG="/tmp/sglang_24g_${MODE}.log"
MODEL_PATH=./model/Qwen4-35B-A3B-NVFP4
case "$MODE" in
  dflash2) DRAFT=./model/Qwen4-35B-A3B-Dflash2-FP8 ;;
  dmtp)    DRAFT=./model/Qwen4-35B-A3B-DMTP-FP8 ;;
  mtp|none) DRAFT="" ;;
  *) echo "unknown mode $MODE"; exit 2 ;;
esac

echo "== check-env =="
sglang-qwen4-check-env 2>&1 | tail -25 || true

if curl -s -m 2 "http://127.0.0.1:${PORT}/health_generate" >/dev/null 2>&1; then
  echo "== server already up on :${PORT} =="
else
  echo "== starting server (mode=$MODE) -> $LOG =="
  MODEL_PATH="$MODEL_PATH" DRAFT_MODEL_PATH="$DRAFT" PORT="$PORT" SPEC_MODE="$([ "$MODE" = none ] && echo mtp || echo "$MODE")" \
    setsid bash scripts/launch_server_24g.sh >"$LOG" 2>&1 &
  echo "pid=$!  waiting for /health_generate ..."
  for i in $(seq 1 180); do
    if curl -s -m 2 "http://127.0.0.1:${PORT}/health_generate" >/dev/null 2>&1; then
      echo "server UP after $((i*10))s"; break
    fi
    if ! pgrep -f "sglang.launch_server" >/dev/null; then
      echo "!! server process died; last 40 log lines:"; tail -40 "$LOG"; exit 1
    fi
    sleep 10
  done
fi

echo "== bench: 8k prompt, 256 out, 1 conc =="
.venv/bin/python tests/bench_server.py --base-url "http://127.0.0.1:${PORT}" \
  --model Qwen4-35B-A3B-NVFP4 --prompt-tokens 8000 --output-tokens 256 2>&1 | tail -25

echo "== gpu =="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv,noheader