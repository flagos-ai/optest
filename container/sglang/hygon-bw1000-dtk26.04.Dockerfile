# image-tag: sglang0.5.18-hygon-bw1000-dtk26.04
# runner-backend: BW1000
# SPDX-License-Identifier: Apache-2.0
#
# Standalone Hygon BW1000 SGLang image (vendor-official sglang-das family).
#
# SEED — confirm versions/kernels on the BW1000 runner, then pin them here.
# Built FROM the FlagOS Hygon dtk26.04 runtime (matching the published
# sglang0.5.18-hygon-dtk26.04), which already provides DTK, the AICC toolchain,
# torch, triton (FlagTree) and flag_gems. The HYGON-AI/sglang-das reference adds
# the framework from an internal nightly archive; here we seed from the public
# sourcefind nightly (dtk2604) index. The sglang-fl layer is intentionally
# omitted for now. Open items for the first runner build:
#   - add the DAS accelerator kernels sglang actually needs (vllm/vllm-hcu
#     0.25.1, flash_attn, lightop, aiter, ... — the reference's full list);
#   - confirm the fastapi/starlette/prometheus re-pin is still required;
#   - confirm the DTK env below matches /opt/dtk/env.sh in this base image.
# Verify goal: `import torch / sglang` with no error.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-hygon-dtk26.04:2.3.0
FROM ${BASE_IMAGE}

# Proxy relayed from CI as --build-arg. ARG (not ENV) keeps it out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

SHELL ["/bin/bash", "-c"]

# DTK environment, baked as ENV (see the vLLM Hygon Dockerfile for why). Re-sync
# with the base image's /opt/dtk/env.sh when the DTK package changes.
ENV ROCM_PATH=/opt/dtk \
    DTKROOT=/opt/dtk \
    HIP_PATH=/opt/dtk/hip \
    HYHAL_PATH=/opt/hyhal
ENV PATH=/opt/dtk/bin:/opt/dtk/hip/bin:/opt/dtk/llvm/bin:/opt/hyhal/bin:${PATH}
ENV LD_LIBRARY_PATH=/opt/dtk/lib:/opt/dtk/lib64:/opt/dtk/hip/lib:/opt/dtk/llvm/lib:/opt/hyhal/lib:/opt/hyhal/lib64:${LD_LIBRARY_PATH}

ARG SGLANG_VERSION=0.5.18
ARG DTK_INDEX_URL=https://pypi.sourcefind.cn/nightly/dtk2604/+simple/
ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple

# Server stack pins the sglang-das reference re-pins before installing sglang.
RUN pip uninstall -y starlette fastapi prometheus-fastapi-instrumentator || true \
    && pip install --no-cache-dir --extra-index-url "${EXTRA_PYPI}" \
        "fastapi==0.115.12" "starlette==0.46.2" "prometheus-fastapi-instrumentator==7.1.0"

# SGLang framework + router.
RUN pip install --no-cache-dir \
        --index-url "${DTK_INDEX_URL}" --trusted-host pypi.sourcefind.cn \
        --extra-index-url "${EXTRA_PYPI}" \
        "sglang[diffusion]==${SGLANG_VERSION}" \
        sglang-router

WORKDIR /workspace
