# image-tag: vllm0.32.0-mthreads-mtt-s5000-musa5.2.0
# runner-backend: MTT-S5000
# SPDX-License-Identifier: Apache-2.0
#
# Standalone MooreThreads MTT-S5000 vLLM image (vendor-official vllm_musa family).
#
# SEED — confirm versions on the MTT-S5000 runner, then pin them here.
# Built FROM the FlagOS MooreThreads musa5.2.0 runtime, which already provides the
# MUSA SDK, torch and torch_musa. The MooreThreads/vllm-musa reference builds the
# whole stack from ubuntu:22.04 (MUSA apt stack + an internal MUSA pip index +
# a cargo/rust vllm_rs build); here we only add the vLLM framework on top of the
# runtime. Open items for the first runner build:
#   - resolve vllm_musa + vllm as prebuilt wheels from the MUSA index, pinning
#     exact versions; fall back to the vllm-musa source build only if no wheel
#     resolves;
#   - confirm the MUSA env below matches the base image.
# Verify goal: `import torch_musa / torch / vllm / vllm_musa` with no error.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-mthreads-musa5.2.0:2.3.0
FROM ${BASE_IMAGE}

# Proxy relayed from CI as --build-arg. ARG (not ENV) keeps it out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

SHELL ["/bin/bash", "-c"]

# MUSA environment, baked as ENV (the vllm-musa JIT reads MATE_MUSA_ARCH_LIST at
# runtime). Re-sync with the base image when the MUSA SDK changes.
ENV MUSA_HOME=/usr/local/musa
ENV PATH=/usr/local/mtshmem/bin:${MUSA_HOME}/bin:${MUSA_HOME}/mudnn/bin:${PATH}
ENV LD_LIBRARY_PATH=/usr/local/mtshmem/lib:${MUSA_HOME}/lib:${MUSA_HOME}/mudnn/lib:/usr/local/lib:${LD_LIBRARY_PATH}
ENV MTGPU_TARGET=mp_31 \
    TORCH_MUSA_ARCH_LIST=31 \
    MATE_MUSA_ARCH_LIST=3.1 \
    MTHREADS_VISIBLE_DEVICES=all \
    VLLM_WORKER_MULTIPROC_METHOD=spawn

ARG VLLM_VERSION=0.32.0
ARG VLLM_MUSA_VERSION=0.1.32
ARG MUSA_PIP_INDEX_URL=https://dl.mthreads.com/repo/api/pypi/pypi/simple
ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple

# vLLM + the MUSA platform adapter from the MooreThreads index.
RUN pip install --no-cache-dir --no-deps \
        --index-url "${MUSA_PIP_INDEX_URL}" --trusted-host dl.mthreads.com \
        --extra-index-url "${EXTRA_PYPI}" \
        "vllm==${VLLM_VERSION}" \
        "vllm_musa==${VLLM_MUSA_VERSION}"

WORKDIR /workspace
