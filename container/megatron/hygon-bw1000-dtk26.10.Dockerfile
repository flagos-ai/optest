# image-tag: megatron0.18.2-hygon-bw1000-dtk26.10
# runner-backend: BW1000
# SPDX-License-Identifier: Apache-2.0
#
# Standalone Hygon BW1000 Megatron image (vendor-official Megatron-LM-das family).
#
# SEED — confirm versions/kernels on the BW1000 runner, then pin them here.
# Built FROM the FlagOS Hygon dtk26.10 runtime, which already provides DTK, the
# AICC toolchain, torch, triton (FlagTree) and flag_gems. The HYGON-AI/
# Megatron-LM-das reference adds training kernels from an internal nightly
# archive and runs Megatron from source on PYTHONPATH (not pip-installed); here
# we seed that source checkout and nvidia-resiliency-ext. The run_nhc and
# rccl-tests build stages are skipped (not needed for import verify). Open items
# for the first runner build:
#   - add the DAS training kernels megatron.core needs (apex, transformer-engine,
#     flash_attn, deepspeed, deep-ep, ... — the reference's full list);
#   - pin the Megatron-LM-das ref and nvidia-resiliency-ext version;
#   - confirm the DTK env below matches /opt/dtk/env.sh in this base image.
# Verify goal: `import torch` and `import megatron.core` with no error.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-hygon-dtk26.10:2.3.0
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

ARG MEGATRON_REPO=https://github.com/HYGON-AI/Megatron-LM-das
ARG MEGATRON_REF=core_v0.19.2
ARG DTK_INDEX_URL=https://pypi.sourcefind.cn/nightly/dtk2610/+simple/
ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple

# Resiliency extension (the reference installs it alongside the kernels).
RUN pip install --no-cache-dir --extra-index-url "${EXTRA_PYPI}" \
        nvidia-resiliency-ext==0.7.0

# Megatron-LM-das runs from source on PYTHONPATH (not pip-installed), matching
# the vendor reference.
ENV PYTHONPATH=/workspace/Megatron-LM:${PYTHONPATH}
RUN git clone --recursive "${MEGATRON_REPO}" /workspace/Megatron-LM \
    && cd /workspace/Megatron-LM \
    && git checkout "${MEGATRON_REF}"

WORKDIR /workspace
