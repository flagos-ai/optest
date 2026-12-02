# image-tag: vllm0.32.0-hygon-bw1000-dtk26.10
# runner-backend: BW1000
# SPDX-License-Identifier: Apache-2.0
#
# Standalone Hygon BW1000 vLLM image (vendor-official vllm-hcu / DAS family).
#
# SEED — confirm versions/kernels on the BW1000 runner, then pin them here.
# Built FROM the FlagOS Hygon dtk26.10 runtime, which already provides DTK, the
# AICC toolchain, torch, triton (FlagTree) and flag_gems. The HYGON-AI/
# vllm-plugin-das reference adds the framework from an internal nightly archive;
# here we seed from the public sourcefind nightly (dtk2610) index and install the
# core framework only (vllm + vllm-hcu). Open items for the first runner build:
#   - pin vLLM / vllm-hcu to versions matching the base image torch line;
#   - add the DAS accelerator kernels that `import vllm_hcu` actually requires
#     (flash_attn, lightop, aiter, deepgemm, ... — the reference's full list);
#   - confirm the DTK env below matches /opt/dtk/env.sh in this base image.
# Verify goal: `import torch / vllm / vllm_hcu` with no error.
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

ARG VLLM_VERSION=0.32.0
ARG DTK_INDEX_URL=https://pypi.sourcefind.cn/nightly/dtk2610/+simple/
ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple

# Core vLLM framework for Hygon (vllm + the HCU platform adapter).
RUN pip install --no-cache-dir \
        --index-url "${DTK_INDEX_URL}" --trusted-host pypi.sourcefind.cn \
        --extra-index-url "${EXTRA_PYPI}" \
        "vllm==${VLLM_VERSION}" \
        "vllm-hcu==${VLLM_VERSION}"

WORKDIR /workspace
