# 2×RTX 4090 24GB（TP=2）实测：环境、配置、吞吐与已定位缺陷

> 机型：2×RTX 4090 24GB（vBIOS 解锁，FP8 536.2 TF / BF16 187.1 TF），112C / 503GiB / 3.8TB。
> 上游 repo：`sglang-Qwen4-35B-A3B-4090`（HEAD `de92b56`，v2.7.0，作者按单卡 48GB 设计）。
> 本轮更新：重开 QSA 内核组 + bs=16 图桶，decode 从 376 提到 ~700 tok/s（B=1）/ 4.1–4.4K（B=16 聚合）。
> 2026-12-17 显存再分配：MEM_FRAC 0.80→0.87（纯显存 KV 394,752→922,432 tok，×2.34）+ `SGLANG_QSA_LAZY_HOST_KV=1`
> 主机内存冷层（+2,097,152 tok，总额 2,809,920 tok，×7.1）；见 §9。

## 1. 环境（已按 repo 要求全部装进 venv，不污染系统）

| 项 | 值 |
|---|---|
| venv | `./.venv`（Python 3.12，`python -m venv`，无 system-site-packages） |
| sglang | `pip install --no-build-isolation -e .`（editable，指向 `python/sglang`） |
| torch | `2.14.1+cu130`（**必须 2.14+**：2.12 下任何 `sglang-kernel` 都 ABI 不匹配） |
| sglang-kernel | `0.4.11`（`--no-deps`；0.4.12 元数据钉死 torch 2.15.0，cu130 索引没有） |
| CUDA | `CUDA_HOME=/path/to/cuda-13.0`（nvcc 13.0.88；已从 conda 的 `nvidia/cu13/include` 补 147+83 个头文件软链，否则 `curand.h` 找不到，speculative sampling 的 JIT 编译失败） |
| SM89 扩展 | 23/23 本地重编通过，缓存 `~/.cache/sglang_qwen4_sm89/py312_torch2.14.1_cu130_cu130/` |
| check-env | `FP8(fast_accum)=536.2 TFLOPS \| BF16=187.1 TFLOPS -> UNLOCKED` |

启动（零环境变量，`24g` profile 已内置本轮验证的最佳开关）：

```bash
cd sglang-qwen4-35b-4090x2
export PATH=$PWD/.venv/bin:$PATH CUDA_HOME=/path/to/cuda-13.0
MODEL_PATH=./model/Qwen4-35B-A3B-NVFP4 DRAFT_MODEL_PATH=./model/Qwen4-35B-A3B-Dflash2-FP8 \
  bash scripts/launch_server_24g.sh
```

`PROFILE=full` 可回到作者 48GB 的完整内核集（本机 TP=2 下会崩，仅用于二分定位）。
`24g` 块里所有开关都是 `${VAR:-default}` 形式，可单项用环境变量覆盖做二分。

## 2. 显存分配（TP=2，每卡，`--mem-fraction-static 0.87` + Lazy-Host 双层 KV）

| 项 | 每卡 |
|---|---|
| 目标权重（NVFP4 专家 TP 切分 + 其余） | 12.65 GiB（日志 `Load weight end ... mem usage=12.65 GB`） |
| DFlash2 draft | 0.76 GiB |
| Mamba state（64 slot = 16 req × 4 slot/req） | 0.04 conv + 0.95 ssm + 1.99 intermediate_ssm scratch + 0.04 conv scratch ≈ 3.0 GiB |
| KV（纯显存，MEM_FRAC 0.87） | 922,432 tok FP4（K 1.24 GiB + V 1.24 GiB）+ 37,056 tok bf16 侧池（0.08 GiB） |
| KV（默认：Lazy-Host 双层，MEM_FRAC 0.87） | GPU hot 712,768 tok（K/V 0.96+0.96 GiB）+ Lazy-Host cold 2,097,152 tok（最大 5.62 GiB 主机锁页内存，启动时 0 B pinned）+ 37,056 tok bf16 侧池；**总 2,809,920 tok** |
| decode CUDA graph（bs=1..16 verify） | 0.89 GiB（QSA 关闭时 torch fallback 要吃 3.2 GiB，见 §4 #5） |
| 启动完成时剩余可用 | 1.85 GiB（纯显存 0.87）/ 1.87 GiB（双层 0.87） |

- `--max-running-requests` 被 mamba state cache 硬性封顶：`max_mamba_cache_size=64 / 4 slot-per-req = 16`。
  想开 bs=32 必须 `MAX_MAMBA_CACHE_SIZE=128`（state 6.0 GiB + spec scratch 3.9 GiB），
  在 `MEM_FRAC=0.80/0.86/0.87` 下都会报 “Loaded weights leave no GPU memory for the KV cache”，**24 GB 装不下**。
- `MEM_FRAC` 扫描（2026-12-17）：0.80 启动后还剩 **3.51 GiB** 空闲（保守预留未被利用）；
  0.87 时 `available_gpu_mem=1.85 GiB`，16×32k 并发 prefill 峰值 23,497/24,076 MiB（余量 ~0.6 GiB），稳定；
  0.90 在 32k prefill（8192 chunk）时报 OOM：峰值激活 scratch 约 1.15 GiB，而 0.90 启动只剩 1.20 GiB，余量不足。
  所以 **0.87 是兼顾 KV 与长 chunk 激活的安全上界**。
- 双层 KV（`SGLANG_QSA_LAZY_HOST_KV=1`，2M host slots）：GPU 热层之外挂 UVA 零拷贝的主机锁页冷层，
  页面分配器优先给 GPU 热页，超出 712,768 后才按 4096-slot band 惰性 pin 主机内存（启动 0 B）。
  实测 16×64k（1,048,576 tok）与 16×128k（2,097,152 tok）都能完整并发跑完，见 §9。

## 3. 实测吞吐（DFlash2-FP8 draft，`num_draft_tokens=8`，decode graph 桶 bs∈{1,2,4,8,16}）

单请求（conc=1，先 `/flush_cache`）：

| workload | prefill | decode steady | e2e（含 prefill+TTFT） | accept length |
|---|---|---|---|---|
| 1k in / 128 out | 5.3–5.4K tok/s | **~690–730 tok/s** | 336 tok/s | 7.53 |
| 8k in / 64 out | 14.5K tok/s | ~455 tok/s | 91 tok/s | 5.82 |
| 32k in / 32 out | 14.55K tok/s | ~89 tok/s | 12 tok/s | 1.14 |

并发（1k in / 1k out，16 req；客户端窗口会被"请求逐个收尾"拉低，服务端日志给出满批段稳态）：

| conc | prefill 聚合 | decode 聚合（全批稳态，服务端日志） | decode 端到端（含收尾） | accept |
|---|---|---|---|---|
| 8 | 12.7K tok/s | ~2.9–3.0K tok/s | 1.8–2.6K tok/s | 7.5–7.9 |
| 16 | **16.1K tok/s** | **4.1–4.4K tok/s** | 2.6–3.3K tok/s | 7.7–7.9 |

- 对比 QSA 关掉的旧基线（-QSA，bs 桶 1..8）：B=1 decode 376 → **~700**（×1.85），capture 3.2 GiB → 0.89 GiB。
- 对比作者单卡 48GB 参考值（README）：prefill 27.7–31.1K、decode B=1 341.9 / B=8 791 / B=32 3,195。
  - decode B=1 已**超出**作者近 2×（700 vs 342），B=16 聚合 4.1–4.4K 也高于作者 B=32 的 3,195；
  - prefill 单请求 14.5K 只有作者 ~50%（其中 32k in 的 14.55K 与 8k 持平，说明不是长上下文退化，是整体算力/利用率差一截）。
- 观察：2048-in/1024-out × 16 的长输出场景 accept 会从 7.9 塌到 ~1.0（draft 在这条 greedy 轨迹上反复猜空），吞吐跌到 ~1K，属 draft 质量而非适配问题。

### 3.1 为什么 TP=2 prefill 不升反降：跨 socket、无 P2P（2026-12-16 实测）

拓扑与互联（`nvidia-smi topo -m` / `torch.cuda.can_device_access_peer`）：

- GPU0 `17:00.0` 在 NUMA0，GPU1 `ca:00.0` 在 NUMA1，topo 关系为 **SYS**（跨两颗 Xeon 6330 socket + UPI）。
- **CUDA P2P 不可用**：`can_device_access_peer(0,1)=False`，`nvidia-smi topo -p2p` 为 `CNS`；NCCL 日志为 `via SHM/direct`（host 中转），无 NVLink/IB。PCIe 本身负载下是 gen4 x16。
- NCCL all-reduce 微基准（fp32，2 rank，`/tmp/ncclbench/ar_bw.py`）：

| 消息大小 | 默认（2 ch） | `NCCL_MIN_NCHANNELS=8` |
|---|---|---|
| 256 KiB | 0.044 ms / 5.9 GB/s | 0.049 ms / 5.4 GB/s |
| 4 MiB | 0.360 ms / 11.6 GB/s | 0.31–0.34 ms / 12.5–13.6 GB/s |
| 32 MiB（≈8k token 一层 AR） | 2.76 ms / **12.0 GB/s** | 2.26–2.32 ms / **14.5–15.1 GB/s** |
| 128 MiB | 11.0 ms / 12.0 GB/s | 8.9–9.1 ms / 14.7–15.1 GB/s |

通道数 12/16/24 或加大 `NCCL_BUFFSIZE` 都不再提升，8 是甜点。

端到端 A/B（同脚本、flush 后两遍，`NCCL_MIN_NCHANNELS=8`）：

| workload | 默认 | NCCL8 |
|---|---|---|
| 8k in prefill | 14.4–14.6K | **15.5–15.8K（+8%）** |
| 32k in prefill | 14.5K | **15.6K（+7.5%）** |
| conc16 1k/1k prefill 聚合 | 16.1K | **17.6K（+9%）** |
| B=1 decode steady | 687–698 | 688–710（持平） |
| B=16 decode steady | 4.33K | 4.34K（持平） |

量级估算：H=2048、40 层，每层至少 attention o_proj 与 MoE down 两次 row-parallel 归约；8k chunk 单次 AR ≈ 32 MiB，80 次 × 2.3–2.8 ms ≈ **0.18–0.22 s**，占 8k prefill 0.52–0.56 s 的 30–40%。decode 消息小（bs16 verify 一行约 0.5 MiB），被延迟与 draft 计算掩盖，所以加通道只救 prefill。

**彻底解法需要物理/BIOS 层**（本机无免密 sudo，未执行）：确认 BIOS 开 Above-4G/Resizable BAR、关闭导致跨 root-complex P2P 被禁的 ACS 或调整 IOMMU/VT-d，使两卡恢复 P2P；或把两卡插到同一 CPU root complex（当前物理上跨 socket）。软件侧已把 `NCCL_MIN_NCHANNELS=8` 写进 `scripts/launch_server_24g.sh`。sglang custom all-reduce 依赖 P2P，在当前拓扑下无收益。

## 4. 已定位的 TP=2 缺陷（全部有现场日志）

| # | 触发点 | 现象 | 规避 |
|---|---|---|---|
| 1 | `--enable-linear-replayssm-spec` | 首次 prefill 就 `illegal memory access`（`-sm89` 关掉也一样） | `REPLAYSSM_SPEC=0` |
| 2 | hyper-connection 融合（`SM89_HC*` 全组） | 首次 prefill `CUBLAS_STATUS_NOT_SUPPORTED/EXECUTION_FAILED`（先被 HC 内核写坏上下文） | 全组关掉 |
| 3 | `BF16_LT_V2` / `FAST_LOGITS` | decode CUDA graph 捕获阶段 `activation.cuh:327 illegal access` | 关掉（`BF16_LT/GEMV/LT_LM_HEAD` 一并关） |
| 4 | `GATEUP_64` + `MOE_SHARED_FUSE/ASYNC_SHARED` | 能跑，但 prefill 从 5.5K 掉到 1.4K tok/s | 关掉 |
| 5 | ~~bs≥16 图桶~~（已解除） | 之前以为“bs=16 verify graph 越界”：其实是 QSA 关闭时 `torch_qsa_mqa_decode` fallback 里 `torch.full((bs,max_model_len), -inf)` 一把 4 GiB OOM（max_model_len≈8.4M） | **`SGLANG_QWEN4_SM89_QSA=1` + `QSA_TC_DEC=1` + `QSA_PF_V2=1`**，capture 只剩 0.89 GiB，buckets 到 16 |
| 6 | lm_head 预打包（`FP8_LM_HEAD` / `CS_LM_HEAD` / `W4_LMHEAD`） | 按整段 12352 vocab 索引，TP 切分后越界 | 全关（损失 lm_head W4/INT8 加速） |
| 7 | 开启 `FI_GDN`/`FLASHQLA_GDN`/`GDN_CONV_SPLIT`/`GDN_FUSED_NORM_SPLIT`/`FI_GDN_FUSED_NORM` | 能 capture 能跑；8k prefill 14.5K→14.7K、32k 14.55→14.8K，无净收益 | 关（噪声级） |
| 8 | 开启 `DFLASH_TC`/`DFLASH_ATTN` | 能 capture 能跑；prefill 14.4K（-1%），decode 持平 | 关 |
| 9 | 开启 `SUFFIX_DRAFT`/`TREE_VERIFY`/`AUTO_BYPASS` | accept length 7.53→6.74，bs=16 decode 稳态从 4.1K 塌到 ~1.1K | 关 |
| 10 | `MAX_MAMBA_CACHE_SIZE=128`（想开 bs=32） | `ValueError: Loaded weights leave no GPU memory for the KV cache`（0.80 / 0.86 均失败），状态池+spec scratch 约 10 GiB | 保持 64 slot / 16 req |

## 5. 下一步（按收益排序）

0. **跨 socket 无 P2P 是 TP prefill 的硬瓶颈（见 §3.1）**：有条件时在 BIOS/PCIe 拓扑层恢复 P2P（Above-4G/ReBAR、ACS/IOMMU、同 root complex 插槽），NCCL 带宽若能从 15 GB/s 提到 PCIe P2P 的 25+ GB/s，prefill 还有可观空间；`NCCL_MIN_NCHANNELS=8` 已落地。
1. **prefill 仍低于作者单卡**（NCCL8 后 15.6K vs 27.7–31.1K），最大软件头是 #4 的 MoE 共享专家融合和 #2 的 HC 组（都关着）。
   修 #2（HC 组按 per-rank 宽度改 kernel 的 N 假设）和 #4（`GATEUP_64`/`MOE_SHARED_FUSE` 在 TP=2 下的 group 配置）最有希望补回 prefill。
2. **修 #6 lm_head 预打包**：把 vocab 起始偏移按 `tp_rank * vocab_per_rank` 传入而不是 0，可拿回 lm_head W4/INT8 加速（decode 侧收益，尤其 bs=1）。
3. **拆 #3 的 `BF16_LT_V2` 与 `FAST_LOGITS`**：只开一个看 capture 还能不能过（`activation.cuh:327` 来自 plain `silu_and_mul`，可能只是其一）。
4. **bs=32**：24 GB 装不下（#10），除非把 `intermediate_ssm_state_cache`（1.99 GiB）在 TP=2 下想办法省掉或按 tp 切分。
5. 长上下文（32k）accept 掉到 1.14 —— draft 质量限制；KV 容量在 0.87 + 双层 KV 后已不是瓶颈（16×128k 也能并发）。

## 6. 复现脚本

- `scripts/launch_server_24g.sh`：2×24GB 启动器（`24g` profile 默认值 = 本文最佳组合：QSA 组开、HC 组关、`MEM_FRAC=0.87`、`SGLANG_QSA_LAZY_HOST_KV=1` + `HOST_KV_SLOTS=2097152`、`CG_BS_DECODE="1 2 4 8 16"`；`PROFILE=full` 开关）
  纯显存对照：`SGLANG_QSA_LAZY_HOST_KV=0`（KV 922,432 tok）；不想用 host 冷层时直接这样覆盖。
- `scripts/smoke_24g.sh`：check-env → 起服务 → bench → 显存快照
- `/tmp/bench2.py`（本机）：**带 `/flush_cache`** 的测量脚本；`--in --out --conc [--n]`，从 `meta_info` 取 `prefill_latency` / `first_token_latency` / `cached_tokens` / `spec_accept_length`。
  旧 `/tmp/bench.py` 不 flush radix cache，会拿缓存命中当 prefill（曾出 105K tok/s 的假数），不要再用。
- 服务器端自报吞吐在日志里 grep `Decode batch ... gen throughput` / `Prefill batch ... input throughput`，用来核对客户端窗口数。
## 7. 上下文 × 并发 扫描（2026-12-16 第二轮）

测法：`/tmp/sweep2.py`（服务端加 `--decode-log-interval 16`，日志 `/tmp/srv_interval.log`）。
每个 (in, conc) 先 `/flush_cache`，同时发 `conc` 个相同确定性 prompt（greedy、`ignore_eos`、`max_new_tokens=384`；
4k/8k/16k 的 conc=16 格子补测用 1024 输出以让"满批解码段"出现）。
- **prefill** = 总输入 token ÷（首个提交 → 最后一个请求拿到首 token）
- **decode 稳态** = 服务端日志里 `#running-req == conc` 的 `gen throughput` 中位数（剔除首条预热样本）
- **accept** = 同段日志的 `accept len`；**step/s** = decode 稳态 ÷ accept（一次 verify 算一步，主要反映前向本身）

| ctx (in) | conc | prefill tok/s | TTFT(last) s | decode 稳态 tok/s | accept | step/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1024 | 1 | 4,878 | 0.21 | 745 | 7.85 | 94.8 |
| 1024 | 2 | 6,294 | 0.33 | 1,314 | 7.85 | 167.3 |
| 1024 | 4 | 10,518 | 0.39 | 2,116 | 7.85 | 269.5 |
| 1024 | 8 | 12,601 | 0.65 | 2,815 | 7.07 | 398.1 |
| 1024 | 16 | 13,681 | 1.20 | **4,248** | 7.58 | 560.6 |
| 2048 | 1 | 11,124 | 0.18 | 134* | 1.51 | 88.8 |
| 2048 | 2 | 11,829 | 0.35 | 983 | 6.16 | 159.6 |
| 2048 | 4 | 13,909 | 0.59 | 1,309 | 5.69 | 230.1 |
| 2048 | 8 | 14,548 | 1.13 | 1,658 | 4.27 | 388.7 |
| 2048 | 16 | 14,827 | 2.21 | 2,035 | 4.48 | 454.2 |
| 4096 | 1 | 13,918 | 0.29 | 606 | 6.52 | 92.9 |
| 4096 | 2 | 14,565 | 0.56 | 474* | 2.97 | 159.6 |
| 4096 | 4 | 14,672 | 1.12 | 1,727 | 6.47 | 266.8 |
| 4096 | 8 | 14,734 | 2.22 | 2,143 | 5.55 | 386.2 |
| 4096 | 16 | 10,804 | 6.07 | 3,542 | 7.22 | 490.6 |
| 8192 | 1 | 14,401 | 0.57 | 510 | 5.64 | 90.4 |
| 8192 | 2 | 14,581 | 1.12 | 1,062 | 6.55 | 162.1 |
| 8192 | 4 | 14,646 | 2.24 | 1,995 | 7.65 | 260.9 |
| 8192 | 8 | 14,676 | 4.47 | 2,846 | 7.32 | 388.8 |
| 8192 | 16 | 12,391 | 10.58 | 3,526 | 7.70 | 457.9 |
| 16384 | 1 | 14,417 | 1.14 | 687 | 7.85 | 87.4 |
| 16384 | 2 | 14,472 | 2.26 | 1,221 | 7.42 | 164.6 |
| 16384 | 4 | 14,508 | 4.52 | 1,969 | 7.67 | 256.8 |
| 16384 | 8 | 14,518 | 9.03 | 2,721 | 7.21 | 377.3 |
| 16384 | 16 | 13,224 | 19.82 | 3,362 | 7.53 | 446.5 |
| 32768 | 1 | 14,448 | 2.27 | 96 | 1.12 | 85.5 |
| 32768 | 2 | 13,987 | 4.69 | 167 | 1.12 | 149.3 |
| 32768 | 4 | 14,247 | 9.20 | 269 | 1.13 | 237.9 |
| 32768 | 8 | 14,392 | 18.22 | 394 | 1.13 | 347.2 |
| 65536 | 1 | 14,366 | 4.56 | 105 | 1.26 | 83.5 |
| 65536 | 2 | 14,269 | 9.19 | 180 | 1.27 | 141.9 |
| 65536 | 4 | 14,030 | 18.68 | 292 | 1.27 | 229.2 |

\* 2048/conc1 和 4096/conc2 这两格 accept 崩到 1.5/3.0（同一 prompt 的 greedy 轨迹让 draft 连续猜空），decode 数被拉低；
前几轮同配置实测 290 / —(未测)，step/s 仍然落在同 conc 的 85–95 / 160 区间，属 accept 噪声不是调度问题。

**读表结论**
1. **prefill**：ctx ≥ 4k 后单请求就饱和在 **14.4–14.6K tok/s**，与 ctx 无关；并发 ≥ 2 也不涨（prefill 本来就吃满单批算力）。
   1k 短 prompt 单请求只有 4.9K（固定开销占比大），并发 16 能堆到 13.7K。
   16k×16 及更长并发时 prefill 数字掉到 ~11–13K 是因为调度只接纳 14–15 个请求（见下）。
2. **decode 单请求**：ctx 1k–64k 都在 **~85–95 step/s**（一次 verify 读一遍 12.65 GiB 权重，显存带宽瓶颈，ctx 基本无感）。
   tok/s 则完全由 accept 决定：短上下文 accept≈7.8 → ~700 tok/s；32k/64k 这条 prompt 上 accept 掉到 1.1–1.3 → ~100 tok/s。
3. **decode 并发**：step/s 随 conc 近似线性放大到 **~560（1k×16）/ ~490（4k）→ ~450（16k）→ ~350（32k, c8）→ ~230（64k, c4）**，
   上限由 attention 随 ctx 变贵而缓慢下降；tok/s 还要再乘 accept。
   最好一格：**1k×16 = 4,248 tok/s**；16k×16 = 3,362；32k×8 = 394（accept 只有 1.13）。
4. **16k 及以下的 conc=16**：日志里 `#running-req` 只到 14–15（另有 2 个卡在 `#queue-req: 2`），
   即实际同时解码的是 14–15 路；上表的 decode 数是这段平台期的中位数（用 1024 输出补测得到）。
   1k/2k 的 conc16 能跑满 16 路。

## 8. 10k context 真实 prompt 测试（6 种不同文本 × 5 档并发）

§7 用的是随机 token id 的合成 prompt（draft accept 高达 7.5–7.8，偏乐观）。本节换成 6 份真实文档，每份用 `/tokenize` 切成**正好 10,000 token**，greedy 输出 384 token、`ignore_eos`，测聚合 prefill 与 decode 稳态（服务端日志 `#running-req == conc` 段的 `gen throughput` 中位数）。

| prompt | 内容 | accept | decode c1 | c2 | c4 | c8 | c16 | 单路 tok/s@16 | batch step/s@16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| zh_quant_index | 中文技术索引（研究总索引.md） | 3.24 | 275 | 391 | 680 | 1,014 | **1,531** | 95.7 | 29.5 |
| en_abstracts | 英文学术摘要（AutoResearchATnight） | 2.12 | 178 | 296 | 478 | 725 | **998** | 62.4 | 29.5 |
| py_code | Python 源码（sglang model_runner.py） | 4.13 | 243 | 565 | 896 | 1,207 | **1,671** | 104.4 | 25.3 |
| srv_log | 本机 server 日志文本段 | 4.97 | 422 | 614 | 974 | 1,498 | **2,172** | 135.7 | 27.3 |
| zh_handover | 中文交接文档（chaoyu 交接说明_全量.md） | 4.04 | 187 | 553 | 913 | 1,284 | **1,781** | 111.3 | 27.6 |
| ja_readme | 日文 README（maya-4090 README.ja.md，含代码） | 6.20 | 572 | 999 | 1,400 | 2,193 | **3,092** | 193.3 | 31.2 |
| mixed6_x16 | 16 路 = 6 份文档循环混排（异构负载） | 3.94 | — | — | — | — | **1,639** | 102.4 | 26.0 |

**Prefill（10k in）**：单请求 TTFT 0.73–0.75 s（zh_handover 首行是空行/特殊前缀 0.94 s），即 **13.3–13.8K tok/s**；16 路同时到时 TTFT(last) 10.96–11.09 s，聚合 **14.4–14.6K tok/s**，与 §7 的合成 prompt 14.4–14.6K 完全一致 → prefill 不受文本内容与长度（≥4k）影响，只看 token 数。

**Decode 读表**
1. **聚合 decode 完全由 accept 决定**：16 路时 batch step 速率稳定在 **25–31 步/s**（§7 16k×16 合成 prompt 是 27.9 步/s，同一个量），聚合 tok/s ≈ 16 × accept × step/s ≈ 420–500 × accept。
   真实文本 accept 只有 **2.1–6.2**（英文摘要最差 2.12，日文 README 最好 6.20），所以 10k×16 实测落在 **1.0–3.1K tok/s**，明显低于 §7 合成 prompt 的 3.3–3.5K（那是 accept≈7.5 的乐观上界）。
2. **单路**：c1 时 178–572 tok/s，c16 时 62–193 tok/s/路（步速被 16 路分摊），c16 聚合/单路比约 5.4–5.6×。
3. **并发扩展性**：所有 6 份文本 c16 的 `#running-req` 都跑到 16（未出现 §7 的 14–15 路限流），说明 10k 长度下 16 路真并发。
4. **复测稳定性**：c16 全部重跑一轮，decode 偏差 −8%~+7%（zh 1531→1412、en 998→962、py 1671→1787、srv 2172→2119、handover 1781→1762、ja 3092→3155），accept 几乎不变，可复现。

原始数据：`/tmp/realtest_results.jsonl`，脚本 `/tmp/realtest.py`，prompt `/tmp/prompts_10k.json`。

## 9. 显存再分配 + Lazy-Host 双层 KV（2026-12-17）

目标：在不改内核、不掉精度的前提下把 24GB 卡的 KV/上下文容量榨到极限，并用上 503 GiB 主机内存。
`24g` 启动器默认值已改为下述最佳组合（环境变量可逐项覆盖回退）。

### 9.1 配置与结果

| 配置 | GPU KV slots | 主机冷层 slots | 总 KV slots | `available_gpu_mem` |
|---|---:|---:|---:|---:|
| 旧默认 `MEM_FRAC=0.80` | 394,752 | 0 | 394,752 | 3.51 GiB |
| `MEM_FRAC=0.87` 纯显存（`SGLANG_QSA_LAZY_HOST_KV=0`） | **922,432**（×2.34） | 0 | 922,432 | 1.85 GiB |
| **新默认** `MEM_FRAC=0.87` + `LAZY_HOST_KV=1` + `HOST_KV_SLOTS=2,097,152` | 712,768 hot（1.91 GiB K/V） | **2,097,152**（最大 5.62 GiB/rank，启动 0 B pinned） | **2,809,920**（×7.1） | 1.87 GiB |

- `MEM_FRAC` 扫描：0.80 启动后还闲置 3.51 GiB（保守预留）；0.87 下 16×32k prefill 峰值 GPU 23,497/24,076 MiB（余量 ~0.6 GiB）；
  0.90 在 32k prefill（8192-token chunk）OOM（激活 scratch 峰值约 1.15 GiB，0.90 启动只余 1.20 GiB）。**0.87 为安全上界**。
- 吞吐 A/B（0.87 纯显存 vs 0.80 基线，单请求 n=1）：1k/128 prefill 5.7–6.2K、decode 697–710 tok/s；
  8k/64 prefill 15.5–15.6K、decode 438–503；32k/32 prefill 15.5K、decode 90–97；16 并发 1k/1k prefill 17.3–17.4K、
  服务端满批 decode 3.8–4.4K（随 accept 7.3–7.9 波动）。**与基线持平，扩容不牺牲吞吐**。
- 新默认（0.87 + Lazy-Host 2M）复测：1k/128 prefill 5.9K、decode 689 tok/s；8k/64 prefill 15.3–15.4K（decode 471 @ accept 5.82）；
  32k/32 prefill 15.5K、decode 93–94；16 并发 1k/1k prefill 17.2K、服务端满批 decode 4,347–4,431 tok/s（accept 7.94）。短上下文全部落 GPU 热层。

### 9.2 高并发 × 长上下文压力测试（此前 394,752 token 池装不下的档位）

`/tmp/bench2.py --in <ctx> --out 32 --conc 16 --n 16`，每轮先 `/flush_cache`：

| workload | 总 token | 配置 | TTFT(last) | 聚合 prefill | decode 稳态 | accept | 峰值 GPU0/1 |
|---|---:|---|---:|---:|---:|---:|---:|
| 16 × 32k | 524,288 | 0.87 纯显存 | 34.57 s | ~15.2K tok/s | 1,180 tok/s | 1.19 | 23,497 / 23,076 MiB |
| 16 × 32k | 524,288 | 0.87 双层 2M | 35.96 s | ~14.6K tok/s | 1,006 tok/s | 1.18 | — |
| 16 × 64k | 1,048,576 | 0.87 双层 2M | 69.5–72.2 s | ~14.5–15.1K tok/s | 1,213–1,271 tok/s | 1.10–1.11 | — |
| 16 × 128k | 2,097,152 | 0.87 双层 2M | 140.69 s | ~14.9K tok/s | 744 tok/s | 1.07 | 23,527 / 23,108 MiB |

- 全部跑完无 OOM/重排；此前 394,752 token 池连 16×32k（524K）都装不下，16 路会排队/驱逐。
- 16×64k 起超出 GPU 热层（712,768），冷层按 band 惰性 pin 主机内存，主机侧峰值占用远小于 503 GiB。
- `--flush_cache` 后同 prompt 重复请求的 `cached_tokens`/输出在不同轮次会有差异（greedy + FP4 非确定性），
  0.80/0.87 纯显存/双层均存在，与本优化无关。
- ReplaySSM 省 1.99 GiB 的 `intermediate_ssm_state_cache` 仍因 TP=2 下 illegal memory access 不能开（§4 #1）；
  本方案不需要它就能拿到 +528K GPU KV + 2.10M 主机冷 KV。
