# image-tag: vllm0.31.0-thead-ppu-zw810e-ppu2.2.1
# runner-backend: PPU-ZW810E
# SPDX-License-Identifier: Apache-2.0
#
# Standalone T-Head PPU (ZW810E) vLLM image (FlagGems-vllm + flytiger-eco stack).
#
# FlagGems + flaggems-vllm come from the FlagOS daily index; vLLM 0.31.0 and the
# vllm_sail PPU platform plugin are the flytiger-eco vendor wheels pinned by the
# FlagGems-vllm `thead` extra (pyproject.toml), installed --no-deps; then the PPU
# FlashAttention-3 wheel (--no-deps). `import vllm / torch / flag_gems` is all the
# import-only verify needs. vLLM is pinned to 0.31.0 per that `thead` extra; the
# FlagOS T-Head index only publishes 0.24.0+flagos / 0.32.0+flagos, so 0.31 comes
# from the flytiger-eco wheels rather than a +flagos rebuild.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-thead-ppu2.2.1:2.3.0
FROM ${BASE_IMAGE}

# Proxy relayed from CI as --build-arg. ARG (not ENV) keeps it out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG FLAGGEMS_PIN=5.5.0.dev20261129
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261129
ARG FLASH_ATTN_VERSION=3.0.0+v0.2.0.ppu2.2.1
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGOS_THEAD_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-thead/simple
ARG INDEX_URL=https://pypi.org/simple

# Baked ENV so a non-login `docker run ... python` loads the FL plugin path.
ENV FLAGCX_PATH=/flagos/lib/python3.12/site-packages/flagcx \
    VLLM_PLUGINS=fl \
    VLLM_TARGET_DEVICE=empty \
    VLLM_VENDOR="" \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    TORCH_DEVICE_BACKEND_AUTOLOAD=1 \
    GEMS_VENDOR=thead \
    USE_FLAGGEMS=1

# FlagGems (with the PPU split-KV fix) + flaggems-vLLM.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --extra-index-url "${FLAGOS_DAILY_INDEX_URL}" \
        "flag-gems==${FLAGGEMS_PIN}" \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}"

# vLLM 0.31.0 for T-Head PPU: the flytiger-eco vendor wheels pinned by the
# FlagGems-vllm `thead` extra (pyproject.toml) -- real-device vllm plus the
# vllm_sail PPU platform plugin, both --no-deps so the base image torch/triton
# stack is left intact. Direct wheel URLs are index-independent.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir --no-deps \
        "https://pkg.flytiger-eco.com/artifactory/pypi_generic/vllm/0.31.0+v0.1.0.ppu2.2.0/vllm-0.31.0+cu130torch2.13.0ubuntu2404oe-cp312-cp312-linux_x86_64.whl" \
        "https://pkg.flytiger-eco.com/artifactory/pypi_generic/vllm_sail/0.31.0+v0.1.0.ppu2.2.0/vllm_sail-0.31.0+cu130torch2.13.0ubuntu2404oe-cp312-cp312-linux_x86_64.whl"

# PPU FlashAttention-3 (--no-deps: do not perturb the installed vLLM/torch).
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir --no-deps \
        --index-url "${INDEX_URL}" \
        --extra-index-url "${FLAGOS_THEAD_INDEX_URL}" \
        "flash-attn-3==${FLASH_ATTN_VERSION}"

WORKDIR /workspace
