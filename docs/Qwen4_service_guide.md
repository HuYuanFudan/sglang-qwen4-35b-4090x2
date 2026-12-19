# Qwen4 SGLang 服务使用说明

> 适用部署：`/path/to/sglang-qwen4-35b-4090x2`（2 × RTX 4090 24GB，TP=2）  
> 当前模型：`Qwen4-35B-A3B-NVFP4`（草稿模型 `Qwen4-35B-A3B-Dflash2-FP8`）  
> 服务地址：`http://<server-ip>:30000`（本机 `http://127.0.0.1:30000`）  
> 更新时间：2026-12-19

---

## 1. 服务概览

| 项目 | 当前值 |
|---|---|
| 推理框架 | SGLang (`python3 -m sglang.launch_server`) |
| 模型 | `Qwen4-35B-A3B-NVFP4` |
| GPU / 并行 | 2 × RTX 4090 24GB，`--tp-size 2` |
| 服务端口 | `30000`（`0.0.0.0`） |
| API 风格 | OpenAI 兼容 `/v1/*`，另有原生 `/generate` |
| 上下文窗口 | 单请求最大 **262,144 tokens**（输入 + 输出合计） |
| 并发运行请求 | 有效上限 **16 个**（`#running-req`） |
| 总 KV 容量 | **2,809,920 tokens**（GPU 热层 712,768 + 主机冷层 2,097,152） |
| KV 量化 | `fp4_e4m3_block16` |
| 投机解码 | DFLASH，草稿模型 8 draft tokens |
| 运行位置 | tmux session `srv` |
| 运行日志 | `/tmp/srv_final.log` |
| 实时看板 | 5000 端口前端，采样接口 `/api/qwen/realtime`（60Hz） |

---

## 2. 启动、停止与重启

### 2.1 启动前确认

```bash
cd /path/to/sglang-qwen4-35b-4090x2

# 确认没有残留的旧实例
pgrep -af "sglang.launch_server" || true
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader
```

- 必须在仓库根目录下启动，模型路径使用相对路径 `./model/...`。
- Python 环境：`/path/to/sglang-qwen4-35b-4090x2/.venv`
- CUDA 环境：`/path/to/cuda-13.0`
- 只允许运行一个实例；不要同时在两张卡上启动第二个服务。

### 2.2 标准启动命令（tmux `srv`）

```bash
tmux new-session -d -s srv 'cd /path/to/sglang-qwen4-35b-4090x2 && \
export PATH=/path/to/sglang-qwen4-35b-4090x2/.venv/bin:$PATH \
CUDA_HOME=/path/to/cuda-13.0 \
CUDA_VISIBLE_DEVICES=0,1 \
MODEL_PATH=./model/Qwen4-35B-A3B-NVFP4 \
DRAFT_MODEL_PATH=./model/Qwen4-35B-A3B-Dflash2-FP8 && \
bash scripts/launch_server_24g.sh >> /tmp/srv_final.log 2>&1'
```

查看启动日志：

```bash
tail -f /tmp/srv_final.log
# 或者进入 tmux 会话
tmux attach -t srv
```

启动过程需要加载 11 个 safetensors 分片、分配 KV/mamba 缓存并做 CUDA Graph 预热；空闲机器几十秒，若同机有 CPU/内存带宽重任务可能延长到数分钟。

### 2.3 判断启动完成

```bash
# /health 返回 200（响应体为空是正常的）
curl -sf -m 3 http://127.0.0.1:30000/health && echo " health OK"

# 模型列表应包含 Qwen4-35B-A3B-NVFP4，且 max_model_len=262144
curl -s http://127.0.0.1:30000/v1/models
```

日志中出现以下内容即可认为就绪：

```text
max_running_requests is capped to 16 by the mamba state cache (max_mamba_cache_size=64, 4 state slots per request).
max_total_num_tokens=2809920, chunked_prefill_size=8192, max_prefill_tokens=16384,
max_running_requests=16, context_len=262144, ...
The server is fired up and ready to roll!
```

### 2.4 停止 / 重启

```bash
# 停止当前实例
tmux kill-session -t srv

# 确认进程和 30000 端口已释放后再重新启动
pgrep -af "sglang.launch_server" || true
ss -ltnp | grep ':30000' || true
```

然后重新执行 2.2 的启动命令。不要用 `py-spy`、`gdb` 等挂起式调试工具 attach 到 scheduler 进程；SGLang 的 watchdog（300s）可能判定卡死并主动结束整个进程树。

### 2.5 当前启动参数摘要

实际由 `scripts/launch_server_24g.sh` 生成的关键参数：

```text
--model-path ./model/Qwen4-35B-A3B-NVFP4
--served-model-name Qwen4-35B-A3B-NVFP4
--tp-size 2
--context-length 262144
--max-running-requests 32          # 实际被 mamba cache 限制为 16
--kv-cache-dtype fp4_e4m3_block16
--qsa-indexer-dtype fp8_e4m3
--mamba-ssm-dtype bfloat16
--mem-fraction-static 0.87
--chunked-prefill-size 8192
--max-prefill-tokens 16384
--max-mamba-cache-size 64
--cuda-graph-bs-decode 1 2 4 8 16
--speculative-algorithm DFLASH
--speculative-draft-model-path ./model/Qwen4-35B-A3B-Dflash2-FP8
--speculative-num-draft-tokens 8
--reasoning-parser qwen4
--tool-call-parser qwen4
--enable-metrics
```

可通过环境变量覆盖脚本默认值，例如：`MEM_FRAC`、`CONTEXT_LENGTH`、`CHUNK_SIZE`、`MAX_MAMBA_CACHE_SIZE`、`CG_BS_DECODE`。

---

## 3. 调用方式

### 3.1 OpenAI 兼容接口

```bash
curl -s http://127.0.0.1:30000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "你好，简单介绍一下你自己"}],
    "max_tokens": 256,
    "temperature": 0.7
  }'
```

远程地址（同一局域网）：`http://<server-ip>:30000/v1`。服务未配置 API Key，客户端传任意占位值即可。

Python（OpenAI SDK）：

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://<server-ip>:30000/v1",
    api_key="EMPTY",
)

resp = client.chat.completions.create(
    model="Qwen4-35B-A3B-NVFP4",
    messages=[{"role": "user", "content": "你好"}],
    max_tokens=256,
)
print(resp.choices[0].message.content)
```

### 3.2 原生 `/generate` 接口

适合直接传 `input_ids`、控制生成参数或做批量抽取：

```bash
curl -s http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{
    "input_ids": [1, 2, 3, 4],
    "sampling_params": {"max_new_tokens": 64, "temperature": 0.0}
  }'
```

### 3.3 其他常用接口

| 接口 | 说明 |
|---|---|
| `GET /health` | 健康检查，返回 200 即正常（空 body） |
| `GET /v1/models` | 模型名与 `max_model_len`（262144） |
| `GET /metrics` | Prometheus 指标 |
| `GET /get_server_info` | 完整启动参数与运行配置 |
| `POST /flush_cache?timeout=10` | 清空 radix/prefix 缓存；建议在服务空闲时调用，用于释放缓存或做内存敏感测试 |
| `GET /api/qwen/realtime`（5000 端口） | 看板 60Hz 实时采样数据 |

---

## 4. 并发上限与使用建议

### 4.1 有效并发是 16，不是 32

启动参数虽然写了 `--max-running-requests 32`，但：

- mamba state cache 大小为 **64 slots**；
- 每个运行中的请求占用 **4 个 state slot**；
- 因此实际并发上限被硬限制为 `64 / 4 = 16`。

超过 16 个的请求会进入 waiting queue（当前调度策略 `fcfs`，无硬性队列上限配置），等已有请求结束后再被调度。不要依赖无限排队：队列积压会让单请求延迟大幅增加，也会让看板上的平均吞吐看起来很低。

建议：

- 长上下文抽取/批量生成：客户端并发控制在 **8–16**，并限制在途队列，避免一次提交数百个请求。
- 短对话：可以保持 16 个 active，其余排队；建议客户端仍做并发上限（如 16–32 个在途）和超时重试。
- 监控 `#running-req` 和 `#queue-req`；当 `queue` 持续 >10 时，说明提交速率已经超过服务消化能力。

### 4.2 调度与分块参数

- `--chunked-prefill-size 8192`：长 prompt 会被切成 8192 token 的 prefill chunk 逐步执行，但**不会增加单请求上下文上限**。
- `--max-prefill-tokens 16384`：单次 prefill 批次 token 预算相关参数，不是用户请求上限。
- `enable_mixed_chunk=False`、`prefill_decode_interval=0`：prefill 与 decode 分时复用 GPU；队列里有大量长 prompt 时，prefill 会与已有请求的 decode 交替执行。
- DFLASH 草稿解码固定请求 8 draft tokens；decode CUDA Graph batch 桶为 `1, 2, 4, 8, 16`。
- 日志/看板中的 `prefill throughput` 和 `decode throughput` 是时间窗口均摊值；混合负载下不要把它当作纯 kernel 速度，单请求延迟和 `/metrics` 更可靠。

### 4.3 不要与重 CPU / 内存带宽任务同机混跑

本服务是 TP=2 部署，两个 rank 的调度/通信对 CPU 和主机内存带宽敏感。实测同机运行 56 进程的 CPU 评估任务时：

- 主机 `memcpy` 带宽从约 15.3 GB/s 掉到约 9.4 GB/s；
- 空载 8192-token prefill 从约 15.3k tok/s 掉到约 8.6–8.8k tok/s；
- 并发 decode 也会明显下降，看板可能出现 prefill 十几k、decode 几百的假象。

因此：

- 大任务跑抽取时，尽量不要同时跑 56-worker 的 CPU 评估任务；
- 如必须共用，建议把评估任务暂停（`kill -STOP <pid> $(pgrep -P <pid>)`，恢复用 `kill -CONT ...`），或把 workers 降到 8–12，或者迁到别的机器；
- 两张 4090 显存已被本服务占用（每卡约 22–23 GiB / 24 GiB），不要在同卡启动其他 GPU 任务。

---

## 5. 上下文上下限

### 5.1 单请求上限

| 约束 | 数值 | 说明 |
|---|---|---|
| 单请求最大上下文 | **262,144 tokens** | `--context-length 262144`，`/v1/models.max_model_len` 也是 262144 |
| 上下文计算方式 | 输入 prompt + 输出生成合计 | 不是"输入 256K 再加输出" |
| 单请求最低输入 | ≥ 1 token | 没有单独的最小上下文配置项 |
| 分页粒度 | 64 tokens/page | KV 按 `page_size=64` 分配 |
| 自动截断 | 关闭（`allow_auto_truncate=false`） | 超长输入通常会被拒绝/无法正常调度，不要依赖自动裁剪 |

调用时要同时满足：

```text
prompt_tokens + max_new_tokens <= 262,144
```

建议每个请求都显式设置 `max_tokens` / `max_new_tokens`，给输出留足额度，也便于做并发内存预算。

### 5.2 总 KV 容量与显存分层

| 层级 | 容量 | 说明 |
|---|---:|---|
| GPU 热层（hot） | **712,768 tokens** | 每 rank 约 1.91 GiB；访问最快 |
| 主机冷层（cold） | **2,097,152 tokens** | 惰性使用的 pinned host 内存，最大约 5.62 GiB/rank；通过零拷贝访问，明显慢于 GPU 热层 |
| 总 KV 容量 | **2,809,920 tokens** | 所有活跃请求共享，`max_total_num_tokens` |
| 并发活跃请求 | **16** | 由 mamba state cache 限制 |

所有活跃请求的 `prompt + 已生成 + 为 max_new_tokens 预留` 的 KV 总量不能超过 2,809,920 tokens；总量超过约 712,768 tokens 后开始使用主机冷层，速度会下降。理论并发上限与上下文的关系：

- 若 16 个请求同时跑满，平均每个请求最多约 `2,809,920 / 16 = 175,620 tokens`（还必须留出页对齐和输出预留，实际不能顶满）。
- 单请求 1 个可以到 262,144 tokens；但 16 个请求各自 256K 需要约 4.19M tokens，远超总 KV，做不到。
- 由于 `mamba` cache 限制，即使总 KV 有余量，同时活跃的请求也不会超过 16 个。

### 5.3 典型并发 / 上下文组合参考

| 活跃并发 | 每请求上下文（输入+输出） | 合计 tokens | 是否可行 | 性能提示 |
|---:|---:|---:|---|---|
| 1 | 262,144 | 262,144 | 可行 | 全部在 GPU 热层 |
| 8 | 262,144 | 2,097,152 | 容量上可行 | 大量落到主机冷层，明显慢；不建议作为稳态 |
| 16 | 64,000 | 1,024,000 | 已实测可跑 | 约 31 万 token 会走冷层 |
| 16 | 128,000 | 2,048,000 | 已实测可跑 | 大部分走冷层，吞吐低 |
| 16 | 175,620 | 2,809,920 | 理论上限 | 无任何余量，容易页/输出预留不足，不推荐 |
| 16 | 256,000 | 4,096,000 | 不可行 | 超出总 KV 容量约 1.46 倍 |

### 5.4 推荐预算

- **高速区（尽量全部命中 GPU 热层）**：全部活跃请求上下文合计控制在 **≤ 700,000 tokens**。例如 16 并发时，平均每请求控制在 **约 40k–43k tokens** 以内。
- **容量区（允许部分落到主机冷层）**：全部活跃请求合计控制在 **≤ 2.4M–2.5M tokens**（给页对齐、`max_new_tokens` 预留、投机解码和碎片留 10% 以上余量）。
- 16 并发长期跑长 prompt 时，建议单请求 prompt 预算是 **40k tokens 左右**以保住热层性能；确实需要 128k 级别上下文时，接受并发/吞吐下降，并把并发降到 8 或更低。
- 超过总 KV 预算时，SGLang 会进行截断/抢占/重试或直接拒绝请求（`retraction_policy=length`）；客户端应处理 `finish_reason=length`、超时和 4xx/5xx 错误并做重试。

---

## 6. 状态查看与排障

### 6.1 查询实际生效的限制

```bash
curl -s http://127.0.0.1:30000/get_server_info | python3 -c '
import sys, json
j = json.load(sys.stdin)
for k in [
    "served_model_name", "context_length", "max_running_requests",
    "max_mamba_cache_size", "max_total_num_tokens",
    "chunked_prefill_size", "max_prefill_tokens", "page_size",
    "mem_fraction_static", "kv_cache_dtype", "speculative_algorithm"
]:
    print(f"{k}: {j.get(k)}")
'
```

### 6.2 实时指标

```bash
curl -s http://127.0.0.1:30000/metrics | grep -E \
  'num_running_reqs|num_queue_reqs|kv_used_tokens|max_total_num_tokens|spec_accept'

# 5000 端口的 60Hz 看板采样接口
curl -s 'http://127.0.0.1:5000/api/qwen/realtime?window=60'
```

看板字段说明：

- `running`：当前活跃请求数（上限 16）
- `queue`：等待队列长度
- `kv_pct`：KV 使用率（分母为 2,809,920）
- `prefill` / `decode`：60Hz 窗口内的瞬时吞吐（混合负载下波动很大，不能当作单请求速度）
- `accept`：DFLASH 平均接受长度

### 6.3 常见问题

**启动后 `/health` 返回空 body？**  
正常，SGLang 的 `/health` 成功时是 200 空响应；用 `curl -sf ... && echo OK` 判断即可。

**为什么提交 32 并发但只有 16 个在跑？**  
`max_mamba_cache_size=64`、每请求 4 个 mamba state slots，有效上限 16；其余请求在队列等待。要提升需要增大 mamba cache，但 24GB 卡已经没有足够显存余量，不建议在 24GB 配置上硬调。

**为什么 prefill/decode 看板数字很低？**  
先看 `running`/`queue` 是否高，再看是否有 CPU/内存带宽任务同桌争抢；看板是滑动窗口瞬时值，prefill 与 decode 分时会交替归零或降峰。必要时用单请求基准和 `nvidia-smi` 功耗/显存确认。

**如何清理缓存？**  
在没有长请求正在运行时调用：

```bash
curl -X POST 'http://127.0.0.1:30000/flush_cache?timeout=10'
```

**启动 OOM 怎么办？**  
先把 `MEM_FRAC` 降到 `0.80`，并缩小 `CG_BS_DECODE`（例如 `1 4 16`）后重试；不要同时保留旧的占用 GPU 进程。`0.87` 是当前 24GB 配置的已验证默认值。