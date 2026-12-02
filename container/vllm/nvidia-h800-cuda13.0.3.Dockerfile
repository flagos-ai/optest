# image-tag: vllm0.32.0-nvidia-h800-cuda13.0.3
# runner-backend: H800
# SPDX-License-Identifier: Apache-2.0
#
# Standalone NVIDIA H800 vLLM image (FlagOS plugin-FL family).
#
# Mirrors flagos-ai/vllm-plugin-FL docker/cuda: the CUDA development toolkit via
# apt, then real-CUDA upstream vLLM 0.32.0 + flaggems-vllm from the FlagOS daily
# index, then DeepGEMM from source. `import vllm / torch / flag_gems` is all the
# import-only verify needs; the FL plugin wheel itself is layered later by CI.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-nvidia-cuda13.0.3:2.3.0
FROM ${BASE_IMAGE}

# Proxy relayed from CI as --build-arg. ARG (not ENV) keeps it out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG CUDA_VERSION=13.0.3
ARG VLLM_VERSION=0.32.0
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261119
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple

# CUDA development tools for FlashInfer / DeepGEMM / EP kernel JIT compilation.
# These come from the base image's NVIDIA CUDA apt repo, not a public mirror.
RUN CUDA_VERSION_DASH=$(echo "${CUDA_VERSION}" | cut -d. -f1,2 | tr '.' '-') && \
    apt-get update && \
    apt-get install -y --no-install-recommends apt-utils && \
    apt-get install -y --no-install-recommends --allow-change-held-packages \
        cuda-nvcc-${CUDA_VERSION_DASH} \
        cuda-cudart-${CUDA_VERSION_DASH} \
        cuda-nvrtc-${CUDA_VERSION_DASH} \
        cuda-nvrtc-dev-${CUDA_VERSION_DASH} \
        cuda-cuobjdump-${CUDA_VERSION_DASH} \
        libcurand-dev-${CUDA_VERSION_DASH} \
        libcublas-dev-${CUDA_VERSION_DASH} \
        libcusolver-dev-${CUDA_VERSION_DASH} \
        libcusparse-dev-${CUDA_VERSION_DASH} \
        libnuma-dev \
        numactl \
        libdw-dev \
        ffmpeg \
        libsm6 \
        libxext6 \
        libgl1 && \
    rm -rf /var/lib/apt/lists/*

# Ensure nvcc/ptxas are on PATH for runtime JIT; harmless if the base set them.
ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"

# FlagGems-vLLM + real-CUDA upstream vLLM.
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}" --extra-index-url "${FLAGOS_DAILY_INDEX_URL}" \
        "vllm==${VLLM_VERSION}"

# DeepGEMM from source (deep_jit needs nvcc + elfutils/libdwfl from apt above).
RUN PYTHONPATH=/opt/triton \
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    bash -c 'git clone --recursive https://github.com/deepseek-ai/DeepGEMM /workspace/DeepGEMM && \
    cd /workspace/DeepGEMM && \
    ./install.sh'

WORKDIR /workspace
