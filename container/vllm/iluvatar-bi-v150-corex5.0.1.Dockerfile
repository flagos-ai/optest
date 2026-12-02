# image-tag: vllm0.32.0-iluvatar-bi-v150-corex5.0.1
# runner-backend: BI-V150
# SPDX-License-Identifier: Apache-2.0
#
# Standalone Iluvatar BI-V150 vLLM image (FlagOS plugin-FL family).
#
# SEED — confirm the exact wheels on the BI-V150 runner, then pin them here.
# The vllm-plugin-FL reference (docker/iluvatar) extends a PREBUILT CI image; we
# instead build FROM the CoreX 5.0.1 runtime (user-confirmed), which already
# ships torch, triton (FlagTree), flag_gems and flagcx for CoreX. On top we add
# the empty-target vLLM 0.32.0 + flaggems-vllm (FL plugin path), mirroring the
# T-Head recipe's index layout. Open items to pin from the first runner build:
#   - the exact vLLM spec (0.32.0+flagos on the iluvatar index vs a plain
#     empty-target build) and the flaggems-vllm version matching CoreX torch;
#   - whether a vllm-plugin-fl wheel must be added for this backend.
# Verify goal: `import vllm / torch / flag_gems` with no error.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-iluvatar-corex5.0.1:2.3.0
FROM ${BASE_IMAGE}

# Proxy relayed from CI as --build-arg. ARG (not ENV) keeps it out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

ENV DEBIAN_FRONTEND=noninteractive \
    VLLM_PLUGINS=fl \
    VLLM_TARGET_DEVICE=empty \
    GEMS_VENDOR=iluvatar
SHELL ["/bin/bash", "-c"]

ARG VLLM_VERSION=0.32.0+flagos
ARG FLAGGEMS_VLLM_VERSION=0.3.0.dev20261119
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGOS_ILUVATAR_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-iluvatar/simple
ARG INDEX_URL=https://pypi.org/simple

# flaggems-vLLM on top of the CoreX runtime (torch/triton/flag_gems from base).
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --extra-index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --extra-index-url "${FLAGOS_ILUVATAR_INDEX_URL}" \
        "flaggems-vllm==${FLAGGEMS_VLLM_VERSION}"

# vLLM (empty-target +flagos wheel from the iluvatar index).
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --index-url "${INDEX_URL}" \
        --extra-index-url "${FLAGOS_ILUVATAR_INDEX_URL}" \
        "vllm==${VLLM_VERSION}"

WORKDIR /workspace
