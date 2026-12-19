#!/usr/bin/env bash
# Run the 2x RTX 4090 24GB profile inside the container image.
#   bash docker/run_24g.sh                 -> check-env
#   bash docker/run_24g.sh bash            -> interactive shell
#   bash docker/run_24g.sh bash scripts/launch_server_24g.sh
set -euo pipefail
cd "$(dirname "$0")/.."
REPO="$PWD"
CKPT="$REPO/model"

exec docker run --rm -it \
  --gpus all \
  --ipc=host --shm-size=64g \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e CUDA_HOME=/usr/local/cuda \
  -e HF_ENDPOINT=https://hf-mirror.com \
  -v "$CKPT":/work/model:ro \
  -v "$REPO":/work \
  -w /work \
  qwen4-4090:2.7.0 "${@:-sglang-qwen4-check-env}"