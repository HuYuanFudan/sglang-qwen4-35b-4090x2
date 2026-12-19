# 相对上游 v2.7.0 的改动清单

- 上游仓库：<https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090>
- 基线版本：`v2.7.0`
- 基线提交：`de92b56e1f872915031b6a2b9037e6bae59f3405`（"release: v2.7.0 ..."）
- 目标硬件：2 × RTX 4090 24GB（TP=2），112 核 / 503 GiB 主机内存
- 主要模型：`Qwen4-35B-A3B-NVFP4` + 草稿模型 `Qwen4-35B-A3B-Dflash2-FP8`

上游代码面向单卡 RTX 4090 48GB。本仓库面向两张 24GB 4090 做 TP=2 适配，并加入 24GB 启动配置、完整压测报告及运维文档。

## 1. 追踪的引擎代码改动（2 个文件）

### 1.1 `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py`

将 SM89 QSA 快路径中针对单卡 TP=1 的硬编码 head 数改为按 TP 比例判断，使 TP=2 也能进入 SM89 QSA 内核路径：

| 位置 | 上游（TP=1 / 48GB） | 本仓库（TP=1/2 通用） |
|---|---|---|
| prefill/verify QSA 准入 | `layer.tp_q_head_num == 16 and k_cache.shape[1] == 2` | `layer.tp_q_head_num == k_cache.shape[1] * 8` |
| output gate 形状（3D） | `output_gate.shape[1] == 16` | `output_gate.shape[1] == layer.tp_q_head_num` |
| output gate 形状（2D） | `output_gate.shape[1] == 4096` | `output_gate.shape[1] == layer.tp_q_head_num * 256` |
| decode QSA 准入 | `layer.tp_q_head_num == 16 and k_buffer.shape[1] == 2` | `layer.tp_q_head_num == k_buffer.shape[1] * 8` |
| decode QSA TC 形状 | `_qc.shape[1] == 16` | `_qc.shape[1] == k_buffer.shape[1] * 8` |

在 TP=2 下 `tp_q_head_num=8`、KV head 数为 `1`，上述比例判断同时覆盖 TP=1（16/2）与 TP=2（8/1）。该修复使 SM89 QSA 自定义内核正确接入 TP=2 路径，并解决了 TP=2 下长请求后 lazy-host NVFP4 KV 缓存污染、输出 `<|reserved_token_248319|>` 并循环的问题（无需重编 `.so`）。

### 1.2 `python/sglang/srt/layers/sm89_qwen4_ext/check_env.py`

- 上游：检测到单卡 VRAM < 44 GiB 时直接报 48GB 警告。
- 本仓库：统计全部可见 GPU 的总 VRAM；若多卡聚合 ≥ 44 GiB，则输出提示改用 `--tp N`（24GB 配置对应 `scripts/launch_server_24g.sh`）；否则才报 VRAM 不足。
- 本机 `sglang-qwen4-check-env` 显示两张 4090 的 FP8/BF16 为解锁状态。

## 2. 新增的适配与运行文件

| 文件 | 作用 |
|---|---|
| `scripts/launch_server_24g.sh` | 2×24GB 启动器：TP=2、NVFP4、DFlash2-FP8、FP4 KV、`MEM_FRAC=0.87`、`chunked_prefill_size=8192`、`max_mamba_cache_size=64`（有效并发 16）、`context_length=262144`、decode CUDA Graph `1 2 4 8 16`、`NCCL_MIN_NCHANNELS=8`、`SGLANG_QSA_LAZY_HOST_KV=1` + `HOST_KV_SLOTS=2097152`（GPU 热层 712,768 + 主机冷层 2,097,152 = 2,809,920 tokens）；`PROFILE=24g` 下关闭在 TP=2 下崩溃/回退/无收益的 48GB 专用融合开关，`PROFILE=full` 仅供二分定位 |
| `scripts/smoke_24g.sh` | check-env → 启动服务 → 等待 `/health_generate` → 8k/256 bench → 打印显存 |
| `docker/Dockerfile` | 可选的自包含运行镜像（Ubuntu 24.04 / glibc 2.39 / CUDA 13.0，直接安装上游 v2.7.0 预编译 wheel，避免 Debian 12 glibc 2.36 需本地重编 23 个 `.so` 的问题） |
| `docker/run_24g.sh` | 以 `--gpus all` 运行镜像，仓库与 `model/` 以只读/绑定挂载方式传入 |
| `docs/24GB_2x4090.md` | 2×24GB 部署说明：43.6 GiB 权重切分、启动参数、SM89 内核在 per-rank `I=256` 下的行为 |
| `docs/24GB_2x4090_bench.md` | 24GB 适配过程技术报告：显存重分配、Lazy-Host 双层 KV、并发×上下文、TP=2 缺陷清单与 A/B 数据 |
| `docs/Qwen4_service_guide.md` | 30000 端口服务使用说明：启动/停止/重启、并发上限、上下文上下限、调用示例、看板与排障 |
| `REPORT.md` | 2026-12-17 完整真实负载测速报告（单流/聚合/长度扫描/混合 burst/持续闭环，含原始数据说明） |
| `stress/` | 完整压测可复现材料：`bench.py` 等脚本、真实语料 `corpus/`、原始 `results/*.jsonl`、服务端 `logs/`、`charts/*.png` |

## 3. 未入库/运行期内容

- `model/`：模型权重（43.6 GiB 的 NVFP4 主模型 + 约 534 MB 的 DFlash2-FP8 草稿模型）不打进 Git；下载地址与命令见根目录 README。
- `.venv/`：Python 3.12 虚拟环境（实际版本：torch 2.14.1+cu130、triton 3.8.0、sglang-kernel 0.4.11、transformers 5.5.4、flashinfer-python 0.7.6.post1）不入库。
- `python/sglang/srt/layers/sm89_qwen4_ext/lib/*.so`：23 个本地重编 SM89 内核库约 13.8 MiB，仍按上游 `.gitignore` 策略不入 Git（可在目标机运行 `sglang-qwen4-build-ext --into-pkg-lib` 生成，或使用 Docker 镜像内的预编译 wheel）。
- `/tmp/srv_final.log` 等运行期日志不入库。

## 4. 对公开仓库整理所做的非引擎改动

- 将上游 `README.md` / `README_zh.md` 移到 `docs/UPSTREAM_README.md` / `docs/UPSTREAM_README_zh.md`，根目录提供本 2×4090 仓库的 README。
- `stress/build_corpus.py` 的 `REPO` / `MODEL_DIR` 改为基于脚本位置推导，去掉本机绝对路径，便于在其他机器复现语料构建。
- 历史报告/文档中的内网地址已替换为占位符，不改变任何测速数字和结论。
- `.gitignore` 增加 `/model/`、`/.venv/`、`/models`，并显式放行 `stress/logs/*.log` 以保留完整压测日志。