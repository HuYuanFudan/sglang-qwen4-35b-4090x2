#!/usr/bin/env bash
# 2x RTX 4090 24GB launcher for Qwen4-35B-A3B (NVFP4 default, FP8 optional).
#
# The upstream launcher assumes ONE RTX 4090 48GB, where the full 256-expert checkpoint (~24.6 GiB of NVFP4
# weights) is GPU-resident on a single card. A stock 4090 has 23.5 GiB, so this profile mirrors the 48 GB card
# across TWO 24 GB cards with tensor parallel 2:
#
#   * weights: ~12.3 GiB per card (MoE experts + dense layers sharded by tp; the PLE n-gram table stays on the
#     host through --ple-offload-embedding, so its ~15 GiB never enters VRAM)
#   * KV: whatever --mem-fraction-static leaves after the weights (fp4_e4m3_block16 QSA KV + mamba state)
#   * every SM89 kernel of this fork is a per-rank kernel, so no kernel change is needed for tp=2;
#     the MoE runs with ep_size=1 (tp sharding of the experts' rows), which the flat NVFP4 kernel takes as
#     "I = n_ff_exp / tp".
#
# Usage:
#   MODEL_PATH=./model/Qwen4-35B-A3B-NVFP4 bash scripts/launch_server_24g.sh
#   MODEL_PATH=./model/Qwen4-35B-A3B-NVFP4 DRAFT_MODEL_PATH=./model/Qwen4-35B-A3B-Dflash2-FP8 \
#       bash scripts/launch_server_24g.sh
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-./model/Qwen4-35B-A3B-NVFP4}"
DRAFT_MODEL_PATH="${DRAFT_MODEL_PATH:-}"
if [ "${REPLAYSSM_SPEC:-1}" = "1" ]; then
  REPLAYSSM_SPEC_ARGS=(--enable-linear-replayssm-spec --linear-replayssm-cache-len "${REPLAYSSM_CACHE_LEN:-32}")
else
  REPLAYSSM_SPEC_ARGS=()
fi
QUANT_MODE="${QUANT_MODE:-auto}" # auto | nvfp4 | fp8
TP="${TP:-2}"

# --- 2x24GB validated profile (benchmarked 2026-12-16, TP=2, ~12.2 GiB/rank) ---------
# Under TP=2 several 48GB-only kernels corrupt memory or fail CUDA-graph capture.
# PROFILE=full restores the author's kernel set (known-broken here, for bisecting only).
if [ "${PROFILE:-24g}" = "24g" ]; then
  # lm_head pre-pack kernels index the full 12352 vocab -> OOB once TP splits it
  export SGLANG_QWEN4_FP8_LM_HEAD="${SGLANG_QWEN4_FP8_LM_HEAD:-0}" SGLANG_QWEN4_SM89_CS_LM_HEAD="${SGLANG_QWEN4_SM89_CS_LM_HEAD:-0}"
  export SGLANG_DMTP_W4_LMHEAD="${SGLANG_DMTP_W4_LMHEAD:-0}" SGLANG_DMTP_DRAFT_W4_LM_HEAD="${SGLANG_DMTP_DRAFT_W4_LM_HEAD:-0}"
  # hyper-connection fusions: illegal memory access on the first prefill
  export SGLANG_QWEN4_SM89_HC="${SGLANG_QWEN4_SM89_HC:-0}" SGLANG_QWEN4_SM89_HC_V2="${SGLANG_QWEN4_SM89_HC_V2:-0}" SGLANG_QWEN4_SM89_HC_V4="${SGLANG_QWEN4_SM89_HC_V4:-0}"
  export SGLANG_QWEN4_SM89_HC_DEC_V6="${SGLANG_QWEN4_SM89_HC_DEC_V6:-0}" SGLANG_QWEN4_SM89_HC_OPT2A="${SGLANG_QWEN4_SM89_HC_OPT2A:-0}"
  export SGLANG_QWEN4_SM89_HC_V24="${SGLANG_QWEN4_SM89_HC_V24:-0}" SGLANG_QWEN4_SM89_HC_V7="${SGLANG_QWEN4_SM89_HC_V7:-0}" SGLANG_QWEN4_SM89_HC_DOWN_RED="${SGLANG_QWEN4_SM89_HC_DOWN_RED:-0}"
  # bf16 gemm / lm_head / logits fast paths: break the decode CUDA-graph capture
  export SGLANG_QWEN4_SM89_BF16_GEMV="${SGLANG_QWEN4_SM89_BF16_GEMV:-0}" SGLANG_QWEN4_SM89_BF16_LT="${SGLANG_QWEN4_SM89_BF16_LT:-0}"
  export SGLANG_QWEN4_SM89_BF16_LT_V2="${SGLANG_QWEN4_SM89_BF16_LT_V2:-0}" SGLANG_QWEN4_SM89_LT_LM_HEAD="${SGLANG_QWEN4_SM89_LT_LM_HEAD:-0}"
  export SGLANG_QWEN4_SM89_FAST_LOGITS="${SGLANG_QWEN4_SM89_FAST_LOGITS:-0}"
  # shared-expert + gate/up fusions: large prefill regression on 2x24GB
  export SGLANG_QWEN4_SM89_GATEUP_64="${SGLANG_QWEN4_SM89_GATEUP_64:-0}" SGLANG_QWEN4_SM89_MOE_SHARED_FUSE="${SGLANG_QWEN4_SM89_MOE_SHARED_FUSE:-0}"
  export SGLANG_QWEN4_SM89_MOE_ASYNC_SHARED="${SGLANG_QWEN4_SM89_MOE_ASYNC_SHARED:-0}"
  # QSA custom kernels (FP8 compressed-attention indexer). Leaving them off makes the
  # decode path fall back to a torch reference that allocates a [bs, max_model_len]
  # -inf tensor (4 GiB at bs=16) -> instant OOM. With them on, capture costs 0.89 GB
  # and B=1 decode roughly doubles (376 -> ~690 tok/s steady).
  export SGLANG_QWEN4_SM89_QSA="${SGLANG_QWEN4_SM89_QSA:-1}" SGLANG_QWEN4_SM89_QSA_TC_DEC="${SGLANG_QWEN4_SM89_QSA_TC_DEC:-1}" SGLANG_QWEN4_SM89_QSA_PF_V2="${SGLANG_QWEN4_SM89_QSA_PF_V2:-1}"
  # GDN / DFLASH-TC / GDN-split fusions: capture fine, but prefill regresses
  # (8k: 14.5K -> 14.4K with DFLASH_TC+ATTN, -> 14.7K with GDN group; noisy, no win)
  export SGLANG_QWEN4_SM89_FI_GDN="${SGLANG_QWEN4_SM89_FI_GDN:-0}" SGLANG_QWEN4_SM89_FLASHQLA_GDN="${SGLANG_QWEN4_SM89_FLASHQLA_GDN:-0}"
  export SGLANG_QWEN4_SM89_GDN_CONV_SPLIT="${SGLANG_QWEN4_SM89_GDN_CONV_SPLIT:-0}" SGLANG_QWEN4_SM89_GDN_FUSED_NORM_SPLIT="${SGLANG_QWEN4_SM89_GDN_FUSED_NORM_SPLIT:-0}"
  export SGLANG_QWEN4_SM89_FI_GDN_FUSED_NORM="${SGLANG_QWEN4_SM89_FI_GDN_FUSED_NORM:-0}"
  export SGLANG_QWEN4_SM89_DFLASH_TC="${SGLANG_QWEN4_SM89_DFLASH_TC:-0}" SGLANG_QWEN4_SM89_DFLASH_ATTN="${SGLANG_QWEN4_SM89_DFLASH_ATTN:-0}"
  # suffix/tree/auto-bypass draft enhancements: accept length drops 7.5 -> 6.7 at bs=1
  # and bs=16 decode collapses to ~1.1k tok/s; keep off for the DFlash2 draft
  export SGLANG_QWEN4_SUFFIX_DRAFT="${SGLANG_QWEN4_SUFFIX_DRAFT:-0}" SGLANG_QWEN4_TREE_VERIFY="${SGLANG_QWEN4_TREE_VERIFY:-0}" SGLANG_QWEN4_AUTO_BYPASS="${SGLANG_QWEN4_AUTO_BYPASS:-0}"
  # Memory budget (2026-12-17, 2x24GB NVFP4 + DFlash2, TP=2):
  #   MEM_FRAC 0.80 left 3.5 GiB unused after startup. 0.87 gives 922,432 pure-GPU
  #   KV tokens (2.34x the 394,752 @0.80) and still survives 16 x 32k concurrent
  #   prefill (peak 23,497/24,076 MiB, ~0.6 GiB margin). 0.90 OOMs during a 32k
  #   prefill: peak activation scratch needs ~1.15 GiB above static.
  #   SGLANG_QSA_LAZY_HOST_KV=1 adds a lazily pinned host-RAM cold tier on top
  #   (UVA zero-copy, 0 B pinned at boot, ~5.6 GiB max per rank for 2M host slots):
  #   712,768 GPU-hot + 2,097,152 host-cold = 2,809,920 total slots. Verified
  #   16 x 64k (1.05M tokens) and 16 x 128k (2.10M tokens) concurrent context.
  MEM_FRAC="${MEM_FRAC:-0.87}"
  # 2x4090 here are on DIFFERENT sockets (topo=SYS) with CUDA P2P disabled
  # (can_device_access_peer=False, NCCL uses SHM/direct host bounce). NCCL picks
  # only 2 channels by default -> ~12 GB/s all-reduce; forcing 8 channels raises
  # it to ~15 GB/s and measured 8k/32k prefill by ~8% (14.5K -> 15.6K). Decode
  # is unchanged (small ARs are latency-bound, not bandwidth-bound).
  export NCCL_MIN_NCHANNELS="${NCCL_MIN_NCHANNELS:-8}"
  # MAX_MAMBA_CACHE_SIZE=64 (4 state slots/req) caps max_running_requests to 16,
  # so 16 is the largest verify graph bucket that can ever be used. Raising the
  # mamba pool to 128 (+3 GB state, +1.9 GB spec scratch) leaves no KV budget
  # inside 24 GB even at MEM_FRAC=0.86.
  CG_BS_DECODE="${CG_BS_DECODE:-1 2 4 8 16}"
  # --enable-linear-replayssm-spec skips the 1.99 GB intermediate_ssm scratch;
  # opt-in via REPLAYSSM_SPEC=1 (see docs/24GB_2x4090_bench.md for TP=2 status).
  if [ "${REPLAYSSM_SPEC:-0}" = "1" ]; then
    REPLAYSSM_SPEC=1
    REPLAYSSM_SPEC_ARGS=(--enable-linear-replayssm-spec --linear-replayssm-cache-len "${REPLAYSSM_CACHE_LEN:-32}")
  else
    REPLAYSSM_SPEC=0
    REPLAYSSM_SPEC_ARGS=()
  fi
  # Dual-tier KV: GPU hot tier + lazy-pinned host RAM cold tier (uses the 503 GiB
  # host memory). Default on for 24g; set SGLANG_QSA_LAZY_HOST_KV=0 for pure-GPU.
  export SGLANG_QSA_LAZY_HOST_KV="${SGLANG_QSA_LAZY_HOST_KV:-1}"
  HOST_KV_SLOTS="${HOST_KV_SLOTS:-2097152}"
fi
                    # 2 x 24 GB == one 48 GB card for this checkpoint
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-30000}"
CHUNK_SIZE="${CHUNK_SIZE:-8192}"
DISABLE_RADIX_CACHE="${DISABLE_RADIX_CACHE:-0}"
HOST_KV_SLOTS="${HOST_KV_SLOTS:-1048576}"
MTP_STEPS="${MTP_STEPS:-3}"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 not found" >&2
  exit 1
fi

# ---- same speculative-mode auto-detection as scripts/launch_server.sh --------------------------------
SPEC_MODE="${SPEC_MODE:-auto}" # auto | dmtp | dflash2 | mtp
IS_DMTP=0
IS_MTP=0
if [[ "${SPEC_MODE}" == "mtp" ]]; then
  IS_MTP=1
elif [[ "${SPEC_MODE}" == "dmtp" ]]; then
  IS_DMTP=1
elif [[ "${SPEC_MODE}" == "dflash2" ]]; then
  IS_DMTP=0
elif [[ -z "${DRAFT_MODEL_PATH}" ]]; then
  IS_MTP=1
elif [[ -f "${DRAFT_MODEL_PATH}/config.json" ]] && grep -qiE '"mtp_prefix"\s*:\s*true|"mtp_t1_residual"\s*:\s*true|mtp_prefix_conditioner|frozen_t1_lowrank_rmsnorm' "${DRAFT_MODEL_PATH}/config.json"; then
  IS_DMTP=1
elif [[ "${DRAFT_MODEL_PATH,,}" == *"dmtp"* ]]; then
  IS_DMTP=1
fi

IS_NVFP4=0
if [[ "${QUANT_MODE}" == "nvfp4" ]]; then
  IS_NVFP4=1
elif [[ "${QUANT_MODE}" == "fp8" ]]; then
  IS_NVFP4=0
else
  if [[ -f "${MODEL_PATH}/hf_quant_config.json" ]] && grep -qi "nvfp4" "${MODEL_PATH}/hf_quant_config.json"; then
    IS_NVFP4=1
  elif [[ "${MODEL_PATH,,}" == *"nvfp4"* ]]; then
    IS_NVFP4=1
  fi
fi

# ---- 24 GB memory profile ---------------------------------------------------------------------------
# NVFP4: ~12.3 GiB of weights per rank -> 0.85 * 23.5 = 20.0 GiB static, ~7.5 GiB left for KV + graphs.
# FP8:   ~18.9 GiB of weights per rank -> 0.92 * 23.5 = 21.6 GiB static, ~2.5 GiB left for KV (short ctx).
if [[ "${IS_NVFP4}" == "1" ]]; then
  SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen4-35B-A3B-NVFP4}"
  if [[ "${IS_DMTP}" == "1" || "${IS_MTP}" == "1" ]]; then
    MEM_FRAC="${MEM_FRAC:-0.84}"
    DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-fp8_e4m3}"
  else
    MEM_FRAC="${MEM_FRAC:-0.86}"
    DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-bfloat16}"
  fi
  MAX_REQS="${MAX_REQS:-32}"
  MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE:-64}"
  ENABLE_HICACHE="${ENABLE_HICACHE:-0}"
  HICACHE_RATIO="${HICACHE_RATIO:-1.5}"
  # 9 decode graphs of the 48 GB profile do not fit next to a 7.5 GiB KV pool on a 24 GB card; the three
  # benchmark shapes (1/8/32) are kept and the gaps are covered by the default graph replay padding.
  CG_BS_DECODE="${CG_BS_DECODE:-1 2 4 8 16 32}"
  export SGLANG_QWEN4_SM89_MOE="${SGLANG_QWEN4_SM89_MOE:-0}"
  export SGLANG_QWEN4_SM89_MOE_V5="${SGLANG_QWEN4_SM89_MOE_V5:-0}"
  export SGLANG_QWEN4_SM89_FP8_MOE_PF="${SGLANG_QWEN4_SM89_FP8_MOE_PF:-0}"
  export SGLANG_QWEN4_SM89_MOE_8TOK="${SGLANG_QWEN4_SM89_MOE_8TOK:-0}"
  export SGLANG_QWEN4_SM89_NVFP4_MOE="${SGLANG_QWEN4_SM89_NVFP4_MOE:-1}"
  export SGLANG_QWEN4_SM89_NVFP4_MOE_SPLIT="${SGLANG_QWEN4_SM89_NVFP4_MOE_SPLIT:-4}"
  export SGLANG_QWEN4_SM89_NVFP4_MOE_SLAB_RED="${SGLANG_QWEN4_SM89_NVFP4_MOE_SLAB_RED:-1}"
  export SGLANG_QWEN4_SM89_FUSED_SWIGLU_QUANT="${SGLANG_QWEN4_SM89_FUSED_SWIGLU_QUANT:-0}"
else
  SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-Qwen4-35B-A3B-FP8}"
  if [[ "${IS_DMTP}" == "1" || "${IS_MTP}" == "1" ]]; then
    MEM_FRAC="${MEM_FRAC:-0.90}"
    DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-fp8_e4m3}"
  else
    MEM_FRAC="${MEM_FRAC:-0.90}"
    DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-bfloat16}"
  fi
  MAX_REQS="${MAX_REQS:-10}"
  MAX_MAMBA_CACHE_SIZE="${MAX_MAMBA_CACHE_SIZE:-48}"
  ENABLE_HICACHE="${ENABLE_HICACHE:-0}"
  HICACHE_RATIO="${HICACHE_RATIO:-2.0}"
  CG_BS_DECODE="${CG_BS_DECODE:-1 2 4 8 10}"
  export SGLANG_QWEN4_SM89_MOE="${SGLANG_QWEN4_SM89_MOE:-1}"
  export SGLANG_QWEN4_SM89_MOE_V5="${SGLANG_QWEN4_SM89_MOE_V5:-1}"
  export SGLANG_QWEN4_SM89_FP8_MOE_PF="${SGLANG_QWEN4_SM89_FP8_MOE_PF:-1}"
  export SGLANG_QWEN4_SM89_FP8_MOE_PF_MIN_M="${SGLANG_QWEN4_SM89_FP8_MOE_PF_MIN_M:-80}"
  export SGLANG_QWEN4_SM89_FP8_MOE_PF_EPI="${SGLANG_QWEN4_SM89_FP8_MOE_PF_EPI:-1}"
  export SGLANG_QWEN4_SM89_MOE_8TOK="${SGLANG_QWEN4_SM89_MOE_8TOK:-1}"
  export SGLANG_QWEN4_SM89_NVFP4_MOE="${SGLANG_QWEN4_SM89_NVFP4_MOE:-0}"
  export SGLANG_QWEN4_SM89_FUSED_SWIGLU_QUANT="${SGLANG_QWEN4_SM89_FUSED_SWIGLU_QUANT:-1}"
fi

# ---- speculative mode switches (unchanged from the 48 GB profile) ------------------------------------
if [[ "${IS_MTP}" == "1" ]]; then
  export SGLANG_MTP_OPT_EARLY_SHARE="${SGLANG_MTP_OPT_EARLY_SHARE:-1}"
  export SGLANG_MTP_OPT_MOE_FP8="${SGLANG_MTP_OPT_MOE_FP8:-1}"
  export SGLANG_MTP_SPLIT_PREFILL_KV_ONLY="${SGLANG_MTP_SPLIT_PREFILL_KV_ONLY:-1}"
  export SGLANG_MTP_LAST_TOKEN_EXTEND="${SGLANG_MTP_LAST_TOKEN_EXTEND:-1}"
  export SGLANG_MTP_FAST_LM_HEAD="${SGLANG_MTP_FAST_LM_HEAD:-cs_i8}"
  export SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING="${SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING:-1}"
  export SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST="${SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST:-1}"
  export SGLANG_DMTP_W4_LMHEAD=0
  export SGLANG_DMTP_DRAFT_W4_LM_HEAD=0
elif [[ "${IS_DMTP}" == "1" ]]; then
  export SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN="${SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN:-1}"
  export SGLANG_DMTP_LAST_TOKEN_MTP="${SGLANG_DMTP_LAST_TOKEN_MTP:-1}"
  export SGLANG_DMTP_MTP_MOE_QUANT="${SGLANG_DMTP_MTP_MOE_QUANT:-fp8}"
  export SGLANG_DMTP_W4_LMHEAD="${SGLANG_DMTP_W4_LMHEAD:-1}"
  export SGLANG_DMTP_DRAFT_W4_LM_HEAD="${SGLANG_DMTP_DRAFT_W4_LM_HEAD:-1}"
  export SGLANG_DMTP_TARGET_SPARSE_VERIFY="${SGLANG_DMTP_TARGET_SPARSE_VERIFY:-1}"
  export SGLANG_DMTP_GQA_SPLITKV="${SGLANG_DMTP_GQA_SPLITKV:-1}"
  export SGLANG_DMTP_DRAFT_FUSIONS="${SGLANG_DMTP_DRAFT_FUSIONS:-1}"
  export SGLANG_DMTP_MTP_KV_SPLIT="${SGLANG_DMTP_MTP_KV_SPLIT:-1}"
  export SGLANG_DMTP_DIRECT_VERIFY_KV="${SGLANG_DMTP_DIRECT_VERIFY_KV:-1}"
  export SGLANG_DMTP_MTP_MATCH_TARGET_KV="${SGLANG_DMTP_MTP_MATCH_TARGET_KV:-1}"
  export SGLANG_DMTP_SPARSE_ACCEPT="${SGLANG_DMTP_SPARSE_ACCEPT:-1}"
  export SGLANG_DMTP_HYBRID_SWA_RING="${SGLANG_DMTP_HYBRID_SWA_RING:-1}"
else
  export SGLANG_DMTP_W4_LMHEAD="${SGLANG_DMTP_W4_LMHEAD:-1}"
  export SGLANG_DMTP_DRAFT_W4_LM_HEAD="${SGLANG_DMTP_DRAFT_W4_LM_HEAD:-1}"
  export SGLANG_QWEN4_SUFFIX_DRAFT="${SGLANG_QWEN4_SUFFIX_DRAFT:-1}"
  export SGLANG_QWEN4_SUFFIX_MIN_MATCH="${SGLANG_QWEN4_SUFFIX_MIN_MATCH:-6}"
  export SGLANG_QWEN4_TREE_VERIFY="${SGLANG_QWEN4_TREE_VERIFY:-1}"
  export SGLANG_QWEN4_TREE_BETA="${SGLANG_QWEN4_TREE_BETA:-0.75}"
  export SGLANG_QWEN4_AUTO_BYPASS="${SGLANG_QWEN4_AUTO_BYPASS:-1}"
  export SGLANG_QWEN4_AUTO_BYPASS_MIN_BS="${SGLANG_QWEN4_AUTO_BYPASS_MIN_BS:-8}"
fi

export CUDA_HOME="${CUDA_HOME:-/home/huyuan/learninfra/cuda13home}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

# ---- shared SM89 optimizations (identical to the 48 GB profile) -------------------------------------
export SGLANG_QWEN4_ONLINE_FP8_DENSE="${SGLANG_QWEN4_ONLINE_FP8_DENSE:-0}"
export SGLANG_QWEN4_ONLINE_FP8_MSE="${SGLANG_QWEN4_ONLINE_FP8_MSE:-0}"
export SGLANG_QWEN4_SM89_QSA="${SGLANG_QWEN4_SM89_QSA:-1}"
export SGLANG_QWEN4_SM89_QSA_TC_DEC="${SGLANG_QWEN4_SM89_QSA_TC_DEC:-1}"
export SGLANG_QWEN4_SM89_QSA_PF_V2="${SGLANG_QWEN4_SM89_QSA_PF_V2:-1}"
export SGLANG_QSA_LAZY_HOST_KV="${SGLANG_QSA_LAZY_HOST_KV:-0}"
export SGLANG_QSA_HOST_KV_SLOTS="${HOST_KV_SLOTS}"
export SGLANG_ENABLE_DFLASH_DRAFT_KV_RING="${SGLANG_ENABLE_DFLASH_DRAFT_KV_RING:-1}"
export SGLANG_QWEN4_SM89_HC="${SGLANG_QWEN4_SM89_HC:-1}"
export SGLANG_QWEN4_SM89_HC_FP8="${SGLANG_QWEN4_SM89_HC_FP8:-0}"
export SGLANG_QWEN4_SM89_HC_V2="${SGLANG_QWEN4_SM89_HC_V2:-1}"
export SGLANG_QWEN4_SM89_HC_V4="${SGLANG_QWEN4_SM89_HC_V4:-1}"
export SGLANG_QWEN4_SM89_GDN="${SGLANG_QWEN4_SM89_GDN:-0}"
export SGLANG_QWEN4_FP8_LM_HEAD="${SGLANG_QWEN4_FP8_LM_HEAD:-draft}"
export SGLANG_QWEN4_SM89_DFLASH_TC="${SGLANG_QWEN4_SM89_DFLASH_TC:-1}"
export SGLANG_QWEN4_SM89_DFLASH_ATTN="${SGLANG_QWEN4_SM89_DFLASH_ATTN:-1}"
export SGLANG_QWEN4_SM89_BF16_GEMV="${SGLANG_QWEN4_SM89_BF16_GEMV:-1}"
export SGLANG_QWEN4_SM89_BF16_LT="${SGLANG_QWEN4_SM89_BF16_LT:-1}"
export SGLANG_QWEN4_SM89_FI_GDN="${SGLANG_QWEN4_SM89_FI_GDN:-1}"
export SGLANG_QWEN4_SM89_FLASHQLA_GDN="${SGLANG_QWEN4_SM89_FLASHQLA_GDN:-1}"
export SGLANG_QWEN4_SM89_BF16_LT_V2="${SGLANG_QWEN4_SM89_BF16_LT_V2:-1}"
export SGLANG_QWEN4_SM89_HC_DEC_V6="${SGLANG_QWEN4_SM89_HC_DEC_V6:-1}"
export SGLANG_QWEN4_SM89_HC_MIN_M="${SGLANG_QWEN4_SM89_HC_MIN_M:-17}"
export SGLANG_QWEN4_SM89_GATEUP_64="${SGLANG_QWEN4_SM89_GATEUP_64:-1}"
export SGLANG_QWEN4_SM89_FAST_LOGITS="${SGLANG_QWEN4_SM89_FAST_LOGITS:-1}"
export SGLANG_QWEN4_SM89_GDN_FUSED_NORM_SPLIT="${SGLANG_QWEN4_SM89_GDN_FUSED_NORM_SPLIT:-1}"
export SGLANG_QWEN4_SM89_LT_LM_HEAD="${SGLANG_QWEN4_SM89_LT_LM_HEAD:-1}"
export SGLANG_QWEN4_SM89_REPLAYSSM="${SGLANG_QWEN4_SM89_REPLAYSSM:-1}"
export SGLANG_QWEN4_SM89_REPLAYSSM_MAX_B="${SGLANG_QWEN4_SM89_REPLAYSSM_MAX_B:-32}"
export SGLANG_QWEN4_REPLAYSSM_LAZY_FOLD_BF16="${SGLANG_QWEN4_REPLAYSSM_LAZY_FOLD_BF16:-1}"
export SGLANG_QWEN4_SM89_REPLAYSSM_COMMIT="${SGLANG_QWEN4_SM89_REPLAYSSM_COMMIT:-1}"
export SGLANG_QWEN4_SM89_HC_OPT2A="${SGLANG_QWEN4_SM89_HC_OPT2A:-1}"
export SGLANG_QWEN4_SM89_HC_V24="${SGLANG_QWEN4_SM89_HC_V24:-2}"
export SGLANG_QWEN4_SM89_HC_V7="${SGLANG_QWEN4_SM89_HC_V7:-2}"
export SGLANG_QWEN4_SM89_HC_DOWN_RED="${SGLANG_QWEN4_SM89_HC_DOWN_RED:-4}"
export SGLANG_QWEN4_SM89_GDN_CONV_SPLIT="${SGLANG_QWEN4_SM89_GDN_CONV_SPLIT:-1}"
export SGLANG_QWEN4_SM89_FI_GDN_FUSED_NORM="${SGLANG_QWEN4_SM89_FI_GDN_FUSED_NORM:-1}"
export SGLANG_QWEN4_SM89_MOE_SHARED_FUSE="${SGLANG_QWEN4_SM89_MOE_SHARED_FUSE:-1}"
export SGLANG_QWEN4_SM89_MOE_ASYNC_SHARED="${SGLANG_QWEN4_SM89_MOE_ASYNC_SHARED:-1}"
export SGLANG_QWEN4_SM89_CS_LM_HEAD="${SGLANG_QWEN4_SM89_CS_LM_HEAD:-1}"
export SGLANG_QWEN4_SM89_QSA_FUSE_GATE="${SGLANG_QWEN4_SM89_QSA_FUSE_GATE:-1}"
export SGLANG_QWEN4_SM89_QSA_PF_V24="${SGLANG_QWEN4_SM89_QSA_PF_V24:-1}"
export SGLANG_QWEN4_SM89_NVFP4_PF_V24="${SGLANG_QWEN4_SM89_NVFP4_PF_V24:-1}"
export SGLANG_QWEN4_SM89_NVFP4_DEC_V24="${SGLANG_QWEN4_SM89_NVFP4_DEC_V24:-1}"

export SGLANG_OPT_DFLASH_AUX_GRAPH=0
export SGLANG_OPT_DFLASH_COMMIT_METADATA=0
export SGLANG_OPT_DFLASH_AUX_OVERLAP=0
export SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH=0
export SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY=1

CACHE_ARGS=()
if [[ "${DISABLE_RADIX_CACHE}" == "1" ]]; then
  CACHE_ARGS+=(--disable-radix-cache --max-mamba-cache-size "${MAX_MAMBA_CACHE_SIZE}")
else
  CACHE_ARGS+=(--mamba-radix-cache-strategy extra_buffer_lazy --max-mamba-cache-size "${MAX_MAMBA_CACHE_SIZE}")
  if [[ "${ENABLE_HICACHE}" == "1" ]]; then
    CACHE_ARGS+=(
      --enable-hierarchical-cache
      --hicache-ratio "${HICACHE_RATIO}"
      --hicache-size 0
      --hicache-write-policy write_through
      --hicache-mem-layout page_first
      --hicache-io-backend kernel
    )
  fi
fi

SPEC_ARGS=()
if [[ "${IS_MTP}" == "1" ]]; then
  SPEC_ARGS+=(
    --speculative-algorithm NEXTN
    --speculative-num-steps "${MTP_STEPS}"
    --speculative-eagle-topk 1
    --speculative-num-draft-tokens "$((MTP_STEPS + 1))"
  )
else
  SPEC_ARGS+=(
    --speculative-algorithm DFLASH
    --speculative-draft-model-path "${DRAFT_MODEL_PATH}"
    --speculative-num-draft-tokens 8
    --speculative-draft-kv-cache-dtype "${DRAFT_KV_DTYPE}"
  )
fi

echo "[24g] model=${MODEL_PATH} tp=${TP} mem_frac=${MEM_FRAC} max_reqs=${MAX_REQS} spec=${SPEC_MODE}"

exec python3 -m sglang.launch_server \
  --model-path "${MODEL_PATH}" \
  --trust-remote-code \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --tp-size "${TP}" \
  --host "${HOST}" --port "${PORT}" \
  --context-length "${CONTEXT_LENGTH:-262144}" \
  --max-running-requests "${MAX_REQS}" \
  --kv-cache-dtype fp4_e4m3_block16 \
  --qsa-indexer-dtype fp8_e4m3 \
  --mamba-ssm-dtype bfloat16 \
  --linear-attn-backend triton \
  --attention-backend triton \
  --moe-runner-backend triton \
  --ple-offload-embedding \
  --ple-offload-backend pinned \
  --mem-fraction-static "${MEM_FRAC}" \
  --chunked-prefill-size "${CHUNK_SIZE}" \
  "${REPLAYSSM_SPEC_ARGS[@]}" \
  "${CACHE_ARGS[@]}" \
  --disable-custom-all-reduce \
  --skip-server-warmup \
  --cuda-graph-backend-prefill disabled \
  --cuda-graph-backend-decode ${CG_BACKEND_DECODE:-full} \
  --cuda-graph-bs-decode ${CG_BS_DECODE} \
  "${SPEC_ARGS[@]}" \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --enable-metrics \
  "$@"