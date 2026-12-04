# image-tag: vllm0.31.0-thead-ppu-zw810e-ppu2.2.1
# runner-backend: PPU-ZW810E
# SPDX-License-Identifier: Apache-2.0
#
# Standalone T-Head PPU (ZW810E) vLLM image (vendor-official vllm_sail stack).
#
# Built FROM the FlagOS T-Head ppu2.2.1 runtime (Python 3.12, torch 2.13.0),
# which already provides the PPU torch stack, triton and flag_gems. T-Head ships
# vLLM as prebuilt PPU wheels from the flytiger-eco generic repo -- real-device
# vllm, the vllm_sail platform plugin, and the deep_gemm kernels -- each a cp312
# wheel built against torch 2.13.0. They install --no-deps so the base image's
# PPU torch/torchvision/torchaudio are kept exactly as the runtime ships them
# (the flytiger pypi index only serves these as source shims that rebuild against
# torch, so the generic-repo wheels are used directly). scikit-learn / xgboost
# (numpy<2) are the pure-Python extras vllm_sail needs. vllm_sail auto-registers
# as the platform plugin, so VLLM_PLUGINS is left unset.
#
# Verify goal: `import torch`, `import vllm` and `import vllm_sail` with no error.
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

ARG VLLM_WHEEL=https://pkg.flytiger-eco.com/artifactory/pypi_generic/vllm/0.31.0+v0.1.0.ppu2.2.0/vllm-0.31.0+cu130torch2.13.0ubuntu2404oe-cp312-cp312-linux_x86_64.whl
ARG VLLM_SAIL_WHEEL=https://pkg.flytiger-eco.com/artifactory/pypi_generic/vllm_sail/0.31.0+v0.1.0.ppu2.2.0/vllm_sail-0.31.0+cu130torch2.13.0ubuntu2404oe-cp312-cp312-linux_x86_64.whl
ARG DEEP_GEMM_WHEEL=https://pkg.flytiger-eco.com/artifactory/pypi_generic/deep_gemm/1.1.0+v1.0.1.ppu2.2.1/deep_gemm-1.1.0+cu130torch2.13.0ubuntu2404oe-cp312-cp312-linux_x86_64.whl
ARG INDEX_URL=https://pypi.org/simple

# vllm_sail / deep_gemm are thin PPU plugins: install --no-deps so their torch
# pins never swap the base PPU torch/torchvision/torchaudio the runtime ships.
RUN pip install --no-cache-dir --no-deps \
        "${VLLM_SAIL_WHEEL}" \
        "${DEEP_GEMM_WHEEL}"

# vLLM with its dependencies, so the pure-Python requirements `import vllm` pulls
# in (regex, transformers, fastapi, ...) are present -- installing it --no-deps
# earlier made the verify fail on `No module named 'regex'`. A constraints file
# pins the base's compiled stack (torch/torchvision/torchaudio/triton) and the
# two plugins just installed, so this resolve keeps every vendor wheel the
# runtime ships and only adds pure-Python packages from the index.
RUN { pip freeze 2>/dev/null \
        | grep -iE '^(torch|torchvision|torchaudio|triton|pytorch-triton|vllm[-_]sail|deep[-_]gemm)==' \
        || true; } > /tmp/vendor-pins.txt \
    && echo "[vendor-pins]" && cat /tmp/vendor-pins.txt \
    && pip install --no-cache-dir -c /tmp/vendor-pins.txt \
        --index-url "${INDEX_URL}" \
        "${VLLM_WHEEL}"

# scikit-learn / xgboost that vllm_sail needs at run time. Pin numpy<2 so neither
# pulls the NumPy 2 ABI that the base ppu2.2 torch (numpy 1.26) cannot load.
# xgboost 3.3.0 is the python>=3.12 pin.
RUN pip install --no-cache-dir -c /tmp/vendor-pins.txt \
        --index-url "${INDEX_URL}" \
        "scikit-learn>=1.5,<2.0" \
        "xgboost==3.3.0" \
        "numpy<2"

WORKDIR /workspace
