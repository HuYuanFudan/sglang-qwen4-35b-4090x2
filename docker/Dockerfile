# Qwen4-35B-A3B on RTX 4090 —— self-contained runtime image
#
# Why Ubuntu 24.04: the prebuilt v2.7.0 wheel ships 23 SM89 .so files built against
# glibc 2.38+. This host is Debian 12 (glibc 2.36), so the .so cannot load and we had to
# rebuild all 23 kernels locally. Ubuntu 24.04 has glibc 2.39 -> the wheels work as-is,
# no rebuild, and nothing from the image touches the host toolchain.
#
# Usage (host needs: dockerd running + nvidia-container-toolkit, both already installed here):
#   docker build -t qwen4-4090:2.7.0 -f docker/Dockerfile docker/
#   bash docker/run_24g.sh            # 2x24GB profile, TP=2
#
# The repo and the weights are bind-mounted, not baked in: models are 44 GB.

FROM nvidia/cuda:13.0.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3-pip \
        curl ca-certificates git vim tmux \
    && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH \
    VIRTUAL_ENV=/opt/venv

# Runtime dependencies are fetched from upstream GitHub Release wheels (no local wheels/ needed):
#   flashinfer_python-0.7.6.post1-py3-none-any.whl
#   sglang_qwen4_4090_cu130-2.7.0-cp312-cp312-linux_x86_64.whl
# Matches the validated source build: torch 2.14.1+cu130, triton 3.8.0,
# sglang-kernel 0.4.11, transformers 5.5.4, flashinfer-python 0.7.6.post1.
RUN pip install --upgrade pip \
 && pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130 \
 && pip install triton==3.8.0 transformers==5.5.4 \
        -i https://mirrors.ustc.edu.cn/pypi/simple \
 && pip install sglang-kernel==0.4.11 --no-deps \
        -i https://mirrors.ustc.edu.cn/pypi/simple \
 && curl -fL -o /tmp/flashinfer_python.whl \
        https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.7.0/flashinfer_python-0.7.6.post1-py3-none-any.whl \
 && curl -fL -o /tmp/sglang_qwen4_4090.whl \
        https://github.com/yhfgyyf/sglang-Qwen4-35B-A3B-4090/releases/download/v2.7.0/sglang_qwen4_4090_cu130-2.7.0-cp312-cp312-linux_x86_64.whl \
 && pip install /tmp/flashinfer_python.whl /tmp/sglang_qwen4_4090.whl \
 && rm -f /tmp/*.whl

WORKDIR /work
CMD ["sglang-qwen4-check-env"]