# Qwen4-35B-A3B-NVFP4 真实负载压测报告（2×RTX 4090 · SGLang · 端口 30000）

- 日期：2026-12-17（20:0x–20:5x）
- 被测机器：debian-22-62，服务 `http://127.0.0.1:30000`，模型 `Qwen4-35B-A3B-NVFP4`
- 进程：PID 1619818 `sglang.launch_server`，日志 `/tmp/srv_final.log`，脚本与原始数据在 `stress/`
- 所有数字均为本轮实测：`/v1/chat/completions` 流式（`temperature=0`，`ignore_eos=true` 固定输出长度），
  服务端 `/metrics` 以 0.1s 采样（`realtime_tokens_total{mode=prefill_compute|decode}`、`cuda_graph_passes_total{mode=decode_cuda_graph}` 作为 decode step 计数），
  每格测前 `/flush_cache`；服务端日志逐格校验"非本客户端请求 = 0、chat 请求计数 = 预期值"。

## 0. 被测服务的关键约束（来自启动参数 + 启动日志 + 源码）

| 项 | 值 |
|---|---|
| TP / 精度 | tp-size 2；NVFP4 权重；KV cache fp4_e4m3_block16；mamba ssm bf16 |
| 上下文 / KV 池 | context-length 262144；`max_total_num_tokens=2809920`（GPU 热层 + host 冷层） |
| chunked prefill | `chunked_prefill_size=8192`，`max_prefill_tokens=16384`（一次 prefill batch 最多 2 个 8192 chunk） |
| **实际并发上限** | 启动参数写 `max_running_requests=32`，但启动日志：**`max_running_requests is capped to 16 by the mamba state cache (max_mamba_cache_size=64, 4 state slots per request)`** → 运行中硬上限 16，超过的请求进入 queue |
| 推测解码 | DFLASH，8 draft tokens（draft 模型 Qwen4-35B-A3B-Dflash2-FP8） |
| CUDA graph | decode 全图 bs=[1,2,4,8,16]；prefill graph 关闭 |
| 调度 | **`enable_mixed_chunk=False`、`prefill_decode_interval=0`、`enable_prefill_delayer=False`** → 每次 forward 要么是 prefill batch，要么是 decode batch，**不做 prefill+decode 混批**（见 §4） |

## 1. 结论速览

| 场景 | 实测最好值 | 说明 |
|---|---|---|
| 单流 prefill（最大） | **15.3K tok/s**（coding 32K：15.34K；chat 32K：15.11K） | 上下文 ≥16K 后稳定在 15.0–15.3K；短 prompt 受 ~0.18s TTFT 固定开销拖累 |
| 单流 decode（最大） | **501 tok/s**（60 条真实短问答里最高；中位 **265**，范围 150–501） | accept 长度中位 **2.92**，decode step 速率中位 93.6/s（每 step ~10.7ms，bs=1） |
| 聚合 prefill（最大） | **15.4K tok/s**（conc=16×8K；长度扫描 4K–32K 均为 15.4–15.5K） | 单流就吃满 chunk（8192 token/步），加压不提速；日志稳态 2 chunk/s = 16.4K tok/s 峰值 |
| 聚合 decode（最大） | **~1.40–1.47K tok/s**（conc=16 稳态 1.40K；conc=20/24/32 分别 1.47K/1.41K/1.39K） | conc>16 只排队不提速（跑满 16 后硬排队）；每流被摊薄到 ~87 tok/s |
| prefill+decode 同时存在 | **不叠加，严格时间分片** | 16 路 decode 跑满时新 prefill **完全得不到调度**（8K prompt TTFT 10.7s 起）；一旦 prefill 被放行，prefill 优先占 ~85–95% 时间，decode 掉到 30–160 tok/s（2%–12%）。持续混合负载下 prefill 13.6–14.9K tok/s + decode 55–146 tok/s。详见 §4 |

---

## 2. 单流（conc = 1）

### 2.1 单流 prefill 随 prompt 长度（2 reps 取中位，每次 /flush_cache）

| 档位 target | coding：实际 token / TTFT / tok/s | chat：实际 token / TTFT / tok/s |
|---:|---|---|
| 512 | 623 / 0.191s / **3273** | 511 / 0.188s / 2727 |
| 1024 | 1201 / 0.187s / 6425 | 1023 / 0.185s / 5523 |
| 2048 | 2040 / 0.189s / 10821 | 2048 / 0.181s / 11311 |
| 4096 | 4090 / 0.284s / **14412** | 4045 / 0.281s / 14415 |
| 8192 | 8185 / 0.553s / 14814 | 8437 / 0.706s / **11959**（超 8192 变 2 chunk） |
| 16384 | 16384 / 1.071s / 15302 | 16034 / 1.053s / 15233 |
| 32768 | 32751 / 2.135s / **15338** | 32069 / 2.123s / 15105 |
| 65536 | 65528 / 4.288s / 15283 | 62744 / 4.122s / 15220 |
| 131072 | 131071 / 8.677s / 15106 | 121252 / 8.071s / 15024 |

- 固定开销：TTFT ≈ 0.18s + tokens / 15.3K。≤2K token 的 prompt 基本被这 0.18s 主导（512 token 只有 2.7–3.3K 有效吞吐）。
- **chunk 边界效应**：chat_8192 实际 8437 token，比 8192 多 245 token，就多走一个 chunk，TTFT 从 0.553s 跳到 0.706s（有效吞吐 14.8K→12.0K）。
- 长上下文没有衰减：128K 仍有 15.0–15.1K tok/s（相对 32K 峰值 -1.5%）。

![single prefill curve](stress/charts/single_prefill_curve.png)

### 2.2 单流 decode：60 条真实短上下文 prompt（上下文 167–897 token，中位 532，输入输出 1024 token，ignore_eos）

| 类别 | n | decode tok/s 中位（min–max） | accept 中位 | step/s 中位 |
|---|---:|---|---:|---:|
| coding | 24 | 269（196–407） | 2.91 | 93.7 |
| chat | 24 | 264（185–501） | 2.88 | 92.9 |
| reasoning | 12 | 266（150–382） | 3.19 | 92.9 |
| **全部** | 60 | **265（150–501）** | **2.92** | **93.6** |

- 最高 501 tok/s（chat，accept 5.53）；最低 150 tok/s。
- **真实 prompt 的 accept 只有 ~2.9**（每 step 验证 8 个 draft，平均接受 2.9 个 token），不是旧文档里合成文本的 7.5。
  decode = step速率(≈93.6/s) × accept(≈2.9) → 265 tok/s。**单流 decode 的瓶颈是 draft 接受率，不是 GPU step 速率。**

### 2.3 单流 decode 随上下文长度（上下文 1K–32K 输出 512 token；64K–128K 输出 256 token）

| 场景 | prompt tokens | TTFT | decode tok/s | accept | step/s |
|---|---:|---:|---:|---:|---:|
| coding 1024 | 1201 | 0.20s | 310 | 3.45 | 91.0 |
| coding 8192 | 8185 | 0.55s | 226 | 2.63 | 86.2 |
| coding 32768 | 32751 | 2.15s | 221 | 2.60 | 85.3 |
| coding 65536 | 65528 | 4.29s | 301 | 3.56 | 86.1 |
| coding 131072 | 131071 | 8.68s | 278 | 3.33 | 86.0 |
| chat 1024 | 1023 | 0.18s | 281 | 3.06 | 92.3 |
| chat 8192 | 8437 | 0.70s | 203 | 2.34 | 88.0 |
| chat 32768 | 32069 | 2.10s | 344 | 4.05 | 86.2 |
| chat 65536 | 62744 | 4.13s | 228 | 2.68 | 86.6 |
| chat 131072 | 121252 | 8.06s | 259 | 3.06 | 85.3 |

- 长上下文让 step 速率从 ~93/s 降到 ~85–86/s（-8%），decode 主要由 accept 波动（2.3–4.1）决定，整体 203–344 tok/s。

---

## 3. 聚合场景（逐步加压）

### 3.1 聚合 decode：conc = 1 → 32（distinct 真实短 prompt，max_tokens=512，ignore_eos）

稳态值取自 0.1s 采样的 `/metrics` 斜率（running 达到峰值 = 稳态窗口）；TTFT/e2e 为请求级统计。

| conc | running 峰 | queue 峰 | 稳态 decode tok/s | step/s | accept/step（总） | 每流 tok/s | TTFT p50 / max | e2e p50 |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| 1 | 1 | 0 | 260 | 95.5 | 2.73 | 260 | 0.21 / 0.21s | 2.14s |
| 2 | 2 | 0 | 477 | 79.4 | 3.00 | 238 | 0.22 / 0.22s | 2.30s |
| 4 | 4 | 0 | 668 | 57.1 | 2.93 | 167 | 0.36 / 0.36s | 3.43s |
| 8 | 8 | 0 | 997 | 44.3 | 2.81 | 125 | 0.47 / 0.47s | 4.58s |
| 12 | 12 | 0 | 1082 | 32.9 | 2.74 | 90 | 0.61 / 0.61s | 5.86s |
| 16 | 16 | 0 | **1395** | 31.1 | 2.80 | 87 | 0.62 / 0.62s | 6.31s |
| 20 | 16 | 4 | **1469** | 29.1 | 3.16 | 92 | 0.65 / 5.65s | 7.15s |
| 24 | 16 | 8 | 1413 | 29.5 | 2.99 | 88 | 0.65 / 6.71s | 7.02s |
| 32 | 16 | 16 | 1386 | 29.8 | 2.91 | 87 | 3.04 / 10.60s | 9.60s |

要点：
- **聚合上限 ~1.40–1.47K tok/s**（conc 16–20 附近；20/24/32 的差异在 ±3% 噪声内，平均 ~1.42K）。
- conc > 16 后 `running` 恒为 16，多余的进 queue（32 路时 queue=16），吞吐不再涨，只增加排队延迟（TTFT max 10.6s）。
- 分片成本：step 速率从 bs=1 的 95.5/s 降到 bs=16 的 31/s（每 step 10.5ms→32ms）；accept 基本不随并发变（2.7–3.0）。因此 16 路聚合 1395 = 260 单流的 **5.4×**（不是 16×）。
- 每流 decode 从 260 → **87 tok/s**（16 路时）。

![agg decode scaling](stress/charts/agg_decode_scaling.png)

### 3.2 聚合 prefill：conc = 1 → 32（distinct 真实 ~8K prompt 混合 coding/chat，max_tokens=16）

| conc | 总 prompt tokens | TTFT p50 / max | wall | 聚合 prefill tok/s（Σtokens / max TTFT） | 备注 |
|---:|---:|---|---:|---:|---|
| 1 | 8,185 | 0.57 / 0.57s | 0.61s | 14417 | = 单流 |
| 2 | 16,622 | 1.15 / 1.23s | 1.28s | 13475 | |
| 4 | 33,101 | 2.20 / 2.28s | 2.36s | 14500 | |
| 8 | 66,087 | 3.44 / 4.39s | 4.54s | 15049 | |
| 12 | 99,258 | 4.50 / 6.49s | 6.69s | 15306 | |
| 16 | 131,904 | 5.53 / 8.58s | 8.77s | **15382** | 峰值 |
| 24 | 198,194 | 7.65 / 13.08s | 13.26s | 15151 | queue 22 |
| 32 | 263,798 | 9.20 / 17.56s | 17.68s | 15024 | queue 30 |

### 3.3 聚合 prefill 随长度（conc=16；128K 档只有 8 条 distinct prompt → conc=8）

| 档位 | n | 总 prompt tokens | TTFT p50 / max | wall | 聚合 tok/s |
|---:|---:|---:|---|---:|---:|
| 1024 | 16 | 16,509 | 1.14 / 1.14s | 1.31s | 14436 |
| 4096 | 16 | 68,349 | 2.89 / 4.40s | 4.59s | **15541** |
| 8192 | 16 | 131,904 | 5.53 / 8.58s | 8.78s | 15378 |
| 16384 | 16 | 259,433 | 9.58 / 16.80s | 17.01s | 15438 |
| 32768 | 16 | 520,834 | 18.60 / 33.79s | 33.99s | 15415 |
| 65536 | 16 | 1,027,700 | 37.04 / 67.65s | 68.13s | 15192 |
| 131072 | 8 | 1,017,917 | 39.69 / 67.97s | 68.33s | 14975 |

要点：
- **聚合 prefill 的墙钟吞吐在所有并发/长度下都是 14.4–15.5K tok/s，和单流 15.3K 几乎一样**。原因：chunked prefill 一次 feed 8192 token 就已经把 GPU 算力打满，多流只是让多个请求轮转填满每个 chunk；`max_prefill_tokens=16384` 时服务端日志稳态就是 2 chunk/s ≈ **16.4K tok/s** 峰值（墙钟值含首尾 chunk 边界所以略低）。
- 因此 **prefill 侧加压唯一效果是拉长 TTFT**：TTFT ≈ 总 token 数 / 15.4K。16 路×64K = 1.03M token 时 TTFT 37–68s；16 路×8K 时 p50 5.5s、max 8.6s；conc=32 时 queue 30、TTFT p50 9.2s / max 17.6s（`running` 也停在 ~15–16）。
- 注意 24/32 档 `d_cache_hit` 有 128/448 token（64 token 的公共前缀命中），占比 <0.2%，可忽略。

![agg prefill](stress/charts/agg_prefill.png)

---

## 4. prefill 与 decode 同时存在时的实际吞吐

### 4.1 机制（源码 + 日志核实）

1. **并发硬上限 16**：`get_num_allocatable_reqs = max_running_requests(16) − running_bs`。当 running=16（如 16 路 decode 跑满），`num_allocatable_reqs=0` → `running_batch.batch_is_full=True` → **waiting 队列里的新 prefill 一个都不入队、零进展**，直到某个 decode 结束空出 slot。
2. **prefill 绝对优先，不混批**：`get_next_batch_to_run()` 中只要 `get_new_batch_prefill()` 能组出 batch（`new_batch is not None`）就执行 prefill，否则才执行 decode。服务端 `enable_mixed_chunk=False`（此参数默认 False，且本 fork 里 speculative 路径也不支持混批）→ **一次 forward 不会同时包含 prefill chunk 和 decode 行**。结果是 GPU 在 prefill 与 decode 之间做粗粒度时间分片，而不是叠加。
3. 一旦某个 chunked prefill 请求被放行（`chunked_req`），它每步继续推进 chunk（每 chunk 8192 token ≈ 0.5s），decode 只能在"这一轮组不出 prefill batch"的间隙插空跑几步。

### 4.2 突发注入实验：D 路稳态 decode 中途注入 P 个长 prompt prefill

（decode 用 16 条 distinct gen_pool 短 prompt，max_tokens=1536（16K 组 3072）；注入点 t=2.5s；所有格 foreign=0。
"prefill-active 阶段" = 第一个 prefill chunk 推进 → 最后一个 prefill 返回；"decode-full 阶段" = 注入 → 第一个 prefill chunk。"

| 组合 | P 总量 | 入队等待（到首个 prefill 推进） | prefill TTFT p50 / max | decode-full 阶段 | prefill-active 阶段：prefill / decode | decode e2e p50 |
|---|---:|---:|---|---|---|---:|
| base D16 P0 | — | — | — | **1488 tok/s**（稳态） | — | 17.4s |
| D16 + P1×8K | 8,185 tok | **10.2s** | 10.75 / 10.75s | 1493 tok/s | 单 chunk ~0.5s（≈16K）；decode 期间基本 0 | 16.2s |
| D16 + P4×32K | 130,003 tok | **11.0s** | 16.5 / 19.1s | 1394 tok/s | **16,963 / 33 tok/s**（decode=2.4%） | 25.4s |
| D16 + P16×8K | 131,904 tok | **12.8s** | 19.5 / 23.3s | 1405 tok/s | **13,041 / 164 tok/s**（decode=12%） | 26.3s |
| D8 + P16×8K | 131,904 tok | **0.5s** | 5.0 / 9.0s | 972 tok/s（注入前） | **16,530 / 49 tok/s**（decode=5%） | 21.1s（纯跑约 12.8s） |
| D16 + P16×16K | 259,433 tok | **21.5s** | 31.1 / 38.9s | 1539 tok/s | **15,298 / 109 tok/s**（decode=7%） | 47.6s |

读法（以 D16 + P16×8K 为例，见下图）：
- 注入 16 个 8K prompt 后 **13.3s 内 prefill 进度 = 0**（16 路 decode 跑满 16 个 slot，prefill 被挡在门外），这段时间 decode 仍是满速 ~1.4–1.5K tok/s；
- 直到有 decode 结束空出 slot，prefill 才被放行：在随后 **10.1s 里 prefill 以 13.0K tok/s 推进（131.5K token）、decode 只剩 164 tok/s**；
- 整个"注入 → prefill 全完成"23.5s 平均：prefill 5.6K tok/s + decode 872 tok/s —— 本质是"前 13s 纯 decode、后 10s 纯 prefill"的串行拼接，**没有并发叠加**。
- 对比 D8 + P16×8K（decode 只有 8 路，不占满 16 slot）：prefill 0.5s 内就被放行，立刻以 16.5K tok/s 全速跑 8s，8 路 decode 被饿到 49 tok/s（5%）；prefill 结束后 decode 恢复 ~1K tok/s。
- prefill-active 阶段两者总吞吐：D16+P16×8K 为 13.0K+0.16K ≈ 13.2K tok/s，反而 **低于** 纯 prefill 16.4K 峰值（chunk 之间插 decode step、切换有损耗）。

![burst timeline](stress/charts/mixed_burst_timeline.png)

### 4.3 持续混合闭环（生产式负载：G 个"长输出"客户端 + L 个"长 prefill"客户端持续循环）

- G 客户端：从 300 条 distinct 真实短 prompt（gen_pool，中位 463 token）循环，每条输出 **512 token**（ignore_eos）→ 请求完立刻发下一条；
- L 客户端：从 160 条 distinct 真实 4K–32K prompt 循环（均值 ~12.7K token），每条输出 32 token → 立刻发下一条；
- 测窗口 = 跑 60s（12/4、4/12 跑 45s）去掉前 5s；全部 foreign=0。

| 配比 | 窗口 | prefill tok/s | decode tok/s | step/s | running 均/峰 | queue 峰 | req/s | 完成数 G/L | G: TTFT p50 / e2e p50 | L: TTFT p50 / p90 |
|---|---|---:|---:|---:|---|---:|---:|---|---|---|
| G8 + L8 | 54.9s | **14,705** | **74** | 1.62 | 13.6 / 16 | 4 | 1.11 | 8 / 69 | 1.57s / **62.6s** | 2.28 / 4.73s |
| G12 + L4 | 40.0s | **13,611** | **146** | 3.23 | 13.9 / 16 | 3 | 1.10 | 12 / 52 | 1.22s / **48.4s** | 2.14 / 3.85s |
| G4 + L12 | 40.0s | **14,872** | **55** | 1.05 | 12.5 / 15 | 5 | 1.10 | 4 / 56 | 1.23s / **49.5s** | 3.56 / 6.01s |

要点：
- 只要有 L 客户端不断喂长 prefill（请求速率 ~1.1 req/s ≈ 14K tok/s），**prefill 拿走 88–97% 的 GPU 时间（13.6–14.9K tok/s，接近纯 prefill 上限 15.4K），decode 只剩 55–146 tok/s（纯 decode 上限 1.40K 的 4–10%）**。
- 后果：G 客户端 512-token 的回答 **e2e 48–63s**（同样 16 路纯 decode 只要 ~6.3s，单流 ~2s）；G 的 TTFT 反而只有 1.2–1.6s（它的 prefill 很短、而且新请求入队时刚好能抢到 prefill 优先）。
- 每 step 的总 accept ~45–52 token（≈15 个 decode 流 × 每流 2.9–3.0），与单流一致——说明 decode 流被"攒"着一次跑一批（所以 steps/s 只有 1–3/s），不是逐流公平调度。
- 三种配比（decode 重/均衡/prefill 重）结果都很接近：**调度器对 prefill 的优先级压过了客户端配比**。

![mixed closed loop](stress/charts/mixed_closed_loop.png)

---

## 5. 解读与建议（针对该机该配置）

1. **容量画像（单副本）**：prefill 算力上限 ≈ 15.4–16.4K tok/s；decode 聚合上限 ≈ 1.4K tok/s（accept 2.9 × ~30 step/s @bs16）；并发硬上限 16（mamba state cache 64 slots ÷ 4 slots/请求）。
2. **交互式 coding 体验**：128K prompt 单流 TTFT 8.1–8.7s，decode 250–300 tok/s；32K ~2.1s；8K ~0.55s。真实代码/日志/对话的 accept 2.9 → 输出速度约为旧合成文本数据（accept 7.5）的 40%，文档里 700 tok/s 的 decode 数字不适用于真实 prompt。
3. **并发**：16 路混合短问答时每流仅 ~87 tok/s；超过 16 只会排队。需要更高并发要加大 `--max-mamba-cache-size`（每 +4 slot 多 1 个并发请求；例如 128 → 32 并发），前提是显存够（启动日志 `available_gpu_mem` 约 1.9–2.8GB，SSM state 0.95GB + intermediate 1.99GB 已占不少）。
4. **不要用长 prefill 和交互 decode 混跑**：在当前调度下（`enable_mixed_chunk=False`，prefill-first，无 delay 保护），一个 8K–16K prompt 的突发即可让新来长 prompt 的 TTFT 拉长 10–21s，或在持续长 prefill 下让所有 decode 掉到 ~5%。若业务既有长 prompt 又有流式输出，建议之一：
   - 限制长 prompt 的并发/入口速率（如把长 prefill 放到单独副本或离线队列）；
   - 尝试给该服务开 `--enable-mixed-chunk`（把 decode 行和 prefill chunk 合进同一个 batch，理论可让 decode 在 prefill 期间继续出 token；但需确认该 fork 的 DFLASH + mamba 路径支持，本轮未测）；
   - 或调小 `--chunked-prefill-size`（如 2048–4096）让 prefill 更细粒度地让出 GPU 给 decode（代价是 prefill 效率可能下降，未测）。
5. **单流 decode 提速方向**：瓶颈是 draft 接受率（2.9）与 step 速率（93.6/s），不是 batch。提高 accept（draft 模型/采样策略）或减少每 step 开销比加并发更有效。

## 6. 数据质量与干扰说明

- 20:26 左右发现**另一个会话/客户端**也在用同一 30000 端口（服务端日志出现约 20 条 `/generate`、16 路并发 decode、~105K token prefill），与单流 prefill 扫描时间重叠。
- 已剔除并**重测**受影响的格：`chat_65536_0` 两次 rep（重测 15.17/15.27K，d_prefill=62744，cache hit=0）、`decode_ctx coding_1024` 一次（重测 accept 3.45、TTFT 0.198s、decode 310 tok/s）。
- 之后所有正式测试（单流 decode/ctx、聚合 decode/prefill/长度、混合 burst/闭环）每格用服务端日志校验：`log_foreign_posts=0` 且 chat 请求数 = 预期（见各 results/*.jsonl 的 `log_foreign_posts` / `log_chat_posts`）。20:27 后未再出现外来请求（仅每秒 1 次 `/metrics` 轮询，负载可忽略）。

## 7. 文件清单（均在本目录 `stress/` 下）

- 脚本：`bench.py`（流式客户端 + metrics 解析 + Sampler）、`build_corpus.py`、`prepare_gen_pool.py`、`warmup.py`、`run_single.py`、`run_agg.py`、`run_mixed.py`、`make_charts.py`
- 语料：`corpus/coding.json`、`corpus/chat.json`、`corpus/decode_pool.json`、`corpus/gen_pool.json`、`corpus/sharegpt_meta.json`
- 结果：`results/single_prefill_curve.jsonl`、`single_decode_pool.jsonl`、`single_decode_ctx.jsonl`、`agg_decode.jsonl`、`agg_prefill.jsonl`、`agg_prefill_len.jsonl`、`mixed_burst.jsonl`、`mixed_closed_loop.jsonl`、`mixed_burst_phases.json` + 对应 `ts_*.json` 时间序列
- 日志：`logs/*.log`；图：`charts/*.png`