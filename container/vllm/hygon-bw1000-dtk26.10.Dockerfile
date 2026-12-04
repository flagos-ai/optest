# image-tag: vllm0.33.0-hygon-bw1000-dtk26.10
# runner-backend: BW1000
# SPDX-License-Identifier: Apache-2.0
#
# Standalone Hygon BW1000 vLLM image (vendor-official DAS stack).
#
# Built FROM the FlagOS Hygon dtk26.10 runtime (Python 3.12, torch 2.13.0), which
# already provides DTK, the AICC toolchain, torch, triton (FlagTree) and
# flag_gems. The DAS vLLM for dtk26.10 is a single ROCm/HIP-built wheel whose
# local version encodes the build matrix (vllm 0.33.0 +dtk2610.torch2130...),
# paired with the `aiter` kernel library (AMD AI Tensor Engine Resource) that the
# ROCm vLLM backend dispatches to. There is no separate `vllm-hcu` adapter in this
# line: the dtk-tagged vllm wheel targets the HIP platform directly and aiter
# supplies the fused kernels.
#
# Both wheels come from the public sourcefind nightly `dtk` index; a public China
# mirror is the extra index for vLLM's pure-Python dependencies (transformers,
# fastapi, pydantic, ...). torch / triton / flag_gems come from the base and are
# NOT reinstalled: the dtk-tagged vllm is built against torch 2.13.0, which the
# base's vendor torch satisfies, so a plain (deps-on) install keeps that matrix.
#
# Verify goal: `import torch` and `import vllm` with no error.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-hygon-dtk26.10:2.3.0
FROM ${BASE_IMAGE}

# Proxy relayed from CI as --build-arg. ARG (not ENV) keeps it out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

SHELL ["/bin/bash", "-c"]

# DTK environment, baked as ENV. GitHub Actions container steps run with `sh`,
# which ignores the base image's profile/bashrc `source /opt/dtk/env.sh`, so the
# essentials that `import torch` needs must be explicit. Re-sync with the base
# image's /opt/dtk/env.sh when the DTK package changes.
ENV ROCM_PATH=/opt/dtk \
    DTKROOT=/opt/dtk \
    HIP_PATH=/opt/dtk/hip \
    HYHAL_PATH=/opt/hyhal
ENV PATH=/opt/dtk/bin:/opt/dtk/hip/bin:/opt/dtk/llvm/bin:/opt/hyhal/bin:${PATH}
ENV LD_LIBRARY_PATH=/opt/dtk/lib:/opt/dtk/lib64:/opt/dtk/hip/lib:/opt/dtk/llvm/lib:/opt/hyhal/lib:/opt/hyhal/lib64:${LD_LIBRARY_PATH}

ARG VLLM_VERSION=0.33.0+dtk2610.torch2130.2612041232.g6d95a5
ARG AITER_VERSION=0.1.9+dtk2610.torch2130.2612041227.g4c011b
ARG DTK_INDEX_URL=https://pypi.sourcefind.cn/nightly/dtk/
ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple

# Vendor DAS vLLM (ROCm/HIP build). Deps-on so vLLM's pure-Python requirements
# resolve from the extra mirror; the base's vendor torch 2.13.0 already satisfies
# the wheel's torch line, so pip keeps it and the baked matrix stands.
# PYTHONPATH=/opt/triton keeps the side-dir FlagTree triton dist-info visible so
# pip treats triton as satisfied and does not pull a fresh generic triton over it.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --index-url "${DTK_INDEX_URL}" --trusted-host pypi.sourcefind.cn \
        --extra-index-url "${EXTRA_PYPI}" \
        "vllm==${VLLM_VERSION}"

# aiter kernel library for the ROCm vLLM backend, pinned to the matching
# dtk2610/torch2130 build from the same nightly index.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --index-url "${DTK_INDEX_URL}" --trusted-host pypi.sourcefind.cn \
        --extra-index-url "${EXTRA_PYPI}" \
        "aiter==${AITER_VERSION}"

WORKDIR /workspace
