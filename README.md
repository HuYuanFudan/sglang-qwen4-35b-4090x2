# sglang-qwen4-35b-4090x2

> **两张消费级 RTX 4090 24GB，把 Qwen4-35B-A3B 的 262K 长上下文服务真正跑起来。**
>
> Run Qwen4-35B-A3B with a 262K context on two consumer RTX 4090s: TP=2, NVFP4, DFlash2 speculative decoding, GPU/host tiered KV cache, SM89 kernel fixes, one-command scripts, Docker, and reproducible real-workload benchmarks.

这是一个面向 **2 × RTX 4090 24GB** 的 SGLang 适配、容量工程与实测复现仓库，基于上游 [yhfgyyf/sglang-Qwen4-35B-A3B-4090](https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090) `v2.7.0`（commit `de92b56`）。我们不只给出启动命令，还把显存边界、并发上限、prefill/decode 吞吐、长上下文容量和 TP=2 内核问题完整测出来、记下来、复现掉。

## 30 秒看懂成果

- 🧠 **模型组合**：Qwen4-35B-A3B MoE（35B 总参 / A3B 激活）NVFP4 主模型，搭配 DFlash2-FP8 草稿模型做投机解码。
- 📏 **长上下文**：单请求最大 **262,144 tokens**；FP4 KV 热层与 pinned host 冷层共同构成约 **2,809,920 slots** 的逻辑 KV 池。
- ⚡ **实测吞吐**：真实 coding/chat 语料下，单流 prefill 峰值约 **15.3K tok/s**，单流 decode 最高 **501 tok/s**，16 路聚合 decode 约 **1.40–1.47K tok/s**。
- 👥 **并发口径**：实际可运行并发为 **16**，超出部分进入 FCFS 队列；不把调度器申请值误报成真实并发能力。
- 🩹 **关键修复**：修正 QSA 自定义注意力路径中按 TP=1 写死的 head 数假设，解决 TP=2 lazy-host KV 缓存污染后输出 `<|reserved_token_248319|>` 并循环的问题。
- 🧪 **完整复现**：[REPORT.md](REPORT.md) 与 [stress/](stress/) 保留压测脚本、原始结果、服务日志和图表；[docs/](docs/) 记录显存分配、Lazy-Host KV、容量扫描和逐文件改动。
- 🚀 **开箱即用**：提供 [启动脚本](scripts/launch_server_24g.sh)、[smoke 测试](scripts/smoke_24g.sh)、[Docker 方案](docker/Dockerfile) 和 [中文服务手册](docs/Qwen4_service_guide.md)。

**适合谁**：想用消费级双卡私有化部署 Qwen4 长上下文/高并发服务的工程师；需要适配 SGLang、SM89 与 TP=2 的研究者；以及要评估 KV 容量、排队边界、prefill/decode 相互影响的 Agent 和性能测试流程。

> 以上数字来自特定硬件、模型版本、语料与调度参数。长 prefill 会显著抢占 decode 时间片，host 冷层 KV 也会带来性能下降；它们是实测参考，不是所有上下文长度和并发组合下的保证值。

**快速入口**：[完整测速报告](REPORT.md) · [相对上游改动](docs/CHANGES_vs_upstream.md) · [服务使用说明](docs/Qwen4_service_guide.md) · [24GB 适配说明](docs/24GB_2x4090.md) · [显存与 KV 技术报告](docs/24GB_2x4090_bench.md) · [上游 README](docs/UPSTREAM_README_zh.md)

## 当前配置摘要

| 项 | 值 |
|---|---|
| GPU / 并行 | 2 × RTX 4090 24GB，`--tp-size 2`（两张卡均为 vBIOS 解锁 FP8/BF16 状态） |
| 主模型 | `Qwen4-35B-A3B-NVFP4`（约 12.2 GiB 权重/卡，PLE 表通过 pinned host memory 卸载） |
| 草稿模型 | `Qwen4-35B-A3B-Dflash2-FP8`（DFLASH，8 draft tokens） |
| KV Cache | `fp4_e4m3_block16`，GPU 热层 712,768 slots（约 1.91 GiB/rank）+ 惰性主机冷层 2,097,152 slots（最大约 5.62 GiB/rank） |
| 总 KV 容量 | **2,809,920 tokens**（所有活跃请求共享） |
| 单请求最大上下文 | **262,144 tokens**（输入 + 输出合计） |
| 有效并发 | **16 个运行中请求**（`max_mamba_cache_size=64` / 4 state slots 每请求；超出进入 FCFS 队列） |
| 显存设置 | `--mem-fraction-static 0.87` |
| Prefill 分块 | `chunked_prefill_size=8192`，`max_prefill_tokens=16384` |
| Decode CUDA Graph | `bs = 1 2 4 8 16`，prefill graph 关闭 |

### 实测性能摘要（真实负载，2026-12-17，详见 [REPORT.md](REPORT.md)）

- 单流 prefill 最高 **15.3K tok/s**；聚合 prefill 稳态 **14.4–15.5K tok/s**（单流/并发几乎相同，受 8192-token chunk 算力限制）。
- 单流真实短问答 decode：中位 **265 tok/s**，最高 501 tok/s（accept 中位约 2.9）。
- 聚合 decode：16 路稳态约 **1.40–1.47K tok/s**；超过 16 并发只排队不提速。
- 当前调度不做 prefill/decode 混批：持续长 prefill 会抢占 GPU 时间片，decode 明显下降；不要把大批长 prompt 与交互式 decode 混跑。与 56 进程 CPU/内存带宽重任务同机也会明显拖慢引擎。

## 1. 下载模型

模型权重不入库。将下面两个模型下载到仓库内 `model/`（目录名需与命令一致）：

```bash
pip install -U modelscope

modelscope download --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --local_dir ./model/Qwen4-35B-A3B-NVFP4

modelscope download --model yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8 \
  --local_dir ./model/Qwen4-35B-A3B-Dflash2-FP8
```

也可从 HuggingFace 获取同名模型：

- <https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4>
- <https://huggingface.co/yhfgyyf/Qwen4-35B-A3B-Dflash2-FP8>
- 可选草稿：<https://modelscope.cn/models/yhfgyyf/Qwen4-35B-A3B-DMTP-FP8>

## 2. 环境配置

要求 Linux x86_64、2 × RTX 4090 24GB、足够主机内存（主机冷层 KV 最大约 5.6 GiB/rank，PLE 表约 19 GiB 驻留主机）、Python 3.12、CUDA 12.8/13.0。

本机验证环境（Python 3.12 venv）：

```text
torch 2.14.1+cu130
triton 3.8.0
sglang-kernel 0.4.11
transformers 5.5.4
flashinfer-python 0.7.6.post1
```

源码安装（Debian 12 / glibc 2.36 必须本地重编 23 个 SM89 `.so`，不能直接用上游预编译 wheel）：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
export CUDA_HOME=/path/to/cuda-13.0    # 需含 nvcc 13.0 与 torch 编译所需头文件
export PATH="$PWD/.venv/bin:$CUDA_HOME/bin:$PATH"

pip install --upgrade pip
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install triton==3.8.0 sglang-kernel==0.4.11 --no-deps transformers==5.5.4
pip install https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.7.0/flashinfer_python-0.7.6.post1-py3-none-any.whl
pip install --no-build-isolation -e .
sglang-qwen4-build-ext --into-pkg-lib

# 验证
sglang-qwen4-check-env
```

说明：`scripts/launch_server_24g.sh` 的 `CUDA_HOME` 默认值指向原实验机的 `/home/huyuan/learninfra/cuda13home`，在其他机器上请按实际路径显式设置 `CUDA_HOME`。完整踩坑记录见 [docs/24GB_2x4090_bench.md](docs/24GB_2x4090_bench.md)。

### 可选：Docker 运行

`docker/` 提供 Ubuntu 24.04 镜像定义（glibc 2.39，直接安装上游 release wheel，无需本地重编 `.so`）；需要宿主机 Docker + nvidia-container-toolkit，并会从 GitHub Releases 下载两个 wheel 到镜像构建阶段：

```bash
docker build -t qwen4-4090:2.7.0 -f docker/Dockerfile docker/
bash docker/run_24g.sh                                   # 默认 check-env
bash docker/run_24g.sh bash scripts/launch_server_24g.sh # 启动服务
```

模型和仓库以 bind mount 方式挂载（模型目录为只读 `/work/model`）。

## 3. 启动服务

```bash
cd sglang-qwen4-35b-4090x2
source .venv/bin/activate
export CUDA_HOME=/path/to/cuda-13.0

MODEL_PATH=./model/Qwen4-35B-A3B-NVFP4 \
DRAFT_MODEL_PATH=./model/Qwen4-35B-A3B-Dflash2-FP8 \
bash scripts/launch_server_24g.sh
```

默认监听 `0.0.0.0:30000`，OpenAI 兼容接口为 `http://<host>:30000/v1`，模型名 `Qwen4-35B-A3B-NVFP4`。服务启动到 `/health` 返回 200 即可用；详细启动/停止/tmux/看板/排障说明见 [docs/Qwen4_service_guide.md](docs/Qwen4_service_guide.md)。

Quick smoke test（需先有模型和 `.venv`）：

```bash
bash scripts/smoke_24g.sh dflash2
```

## 4. 相对上游的主要改动

- 修复 `qwen_sparse_attn_backend.py` 中 SM89 QSA 快路径的 head 数硬编码，使 TP=2（8 Q heads / 1 KV head）正确进入自定义 QSA 内核，并修复 TP=2 lazy-host KV 缓存污染导致的 `<|reserved_token_248319|>` 循环输出。
- `check_env.py` 支持多卡聚合 VRAM 检查并提示 `--tp N`。
- 新增 24GB TP=2 启动器、smoke 脚本、Docker 文件、部署/运维文档和完整压测报告。
- 详细逐文件 diff 与新增文件说明见 [docs/CHANGES_vs_upstream.md](docs/CHANGES_vs_upstream.md)。

## 5. 完整测速报告

- 报告正文：[REPORT.md](REPORT.md)
- 可复现材料：`stress/`（`bench.py`、`run_*.py`、`build_corpus.py`、真实语料 `corpus/`、原始结果 `results/`、服务端日志 `logs/`、图表 `charts/`）
- 早期显存/上下文专项报告：[docs/24GB_2x4090_bench.md](docs/24GB_2x4090_bench.md)

两份报告的负载与目的不同：`REPORT.md` 为 2026-12-17 用真实 coding/chat 语料做的完整真实负载压测；`docs/24GB_2x4090_bench.md` 记录了显存再分配、Lazy-Host KV 与早期合成 prompt 扫描。

## 6. 许可

沿用上游 Apache-2.0 许可，见 [LICENSE](LICENSE)。