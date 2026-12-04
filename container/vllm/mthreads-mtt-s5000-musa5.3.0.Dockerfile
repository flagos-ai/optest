# image-tag: vllm0.32.0-mthreads-mtt-s5000-musa5.3.0
# runner-backend: MTT-S5000
# SPDX-License-Identifier: Apache-2.0
#
# Standalone MooreThreads MTT-S5000 vLLM image (vendor-official vllm_musa stack).
#
# Built FROM the FlagOS MThreads musa5.3.0 runtime (Python 3.12), which already
# provides the MUSA torch stack (torch + torch_musa), triton and flag_gems.
# MThreads ships vLLM as a MUSA-built wheel (vllm 0.32.0+musa) paired with the
# vllm_musa platform plugin (0.1.32) that auto-registers the MUSA backend;
# VLLM_PLUGINS is therefore left unset. Both are prebuilt cp312 wheels from the
# FlagOS flagos-pypi-mthreads repo, installed by direct URL; that repo is also
# the package index, with a China public mirror as the extra index for vLLM's
# pure-Python dependencies (transformers, fastapi, ...). The +musa wheel is built
# against the base's MUSA torch, which already satisfies its torch pin, so a
# deps-on install keeps the base torch / torch_musa stack intact.
#
# Verify goal: `import torch_musa, torch, vllm, vllm_musa` and
# `torch.musa.is_available()` with no error.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-mthreads-musa5.3.0:2.3.0
FROM ${BASE_IMAGE}

# Proxy relayed from CI as --build-arg. ARG (not ENV) keeps it out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

ARG VLLM_WHEEL=https://resource.flagos.net/repository/flagos-pypi-mthreads/packages/vllm/0.32.0%2Bmusa/vllm-0.32.0%2Bmusa-cp312-cp312-linux_x86_64.whl
ARG VLLM_MUSA_WHEEL=https://resource.flagos.net/repository/flagos-pypi-mthreads/packages/vllm-musa/0.1.32/vllm_musa-0.1.32-cp312-cp312-linux_x86_64.whl
ARG MTHREADS_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-mthreads/simple
ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple

# Vendor MUSA vLLM + the vllm_musa platform plugin, by direct wheel URL. Deps-on
# so vLLM's pure-Python requirements resolve from the flagos-pypi-mthreads index
# (extra China mirror for the rest); the base's MUSA torch already satisfies the
# wheel's torch line, so pip keeps it. PYTHONPATH=/opt/triton keeps the side-dir
# FlagTree triton dist-info visible so pip does not pull a fresh generic triton
# over it. vllm_musa auto-registers the MUSA platform (VLLM_PLUGINS unset).
RUN PYTHONPATH=/opt/triton \
    pip install --no-cache-dir \
        --index-url "${MTHREADS_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --trusted-host resource.flagos.net \
        "${VLLM_WHEEL}" \
        "${VLLM_MUSA_WHEEL}"

WORKDIR /workspace
