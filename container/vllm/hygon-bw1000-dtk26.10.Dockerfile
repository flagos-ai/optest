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
# fastapi, pydantic, ...). torch / flag_gems come from the base and are NOT
# reinstalled: the dtk-tagged vllm is built against torch 2.13.0, which the base's
# vendor torch satisfies, so a plain (deps-on) install keeps that matrix.
#
# FlagTree (the triton fork) is updated on top of the base: the pinned HYGON
# dtk2610 build flagtree-hcu-dtk2610==0.7.1.dev20261206 is installed --no-deps
# from the FlagOS daily index (resource.flagos.net, a proxying Nexus repo, hence
# --allow-insecure-host). `triton` stays in the exclude list so no later resolve
# pulls a generic triton over the pinned FlagTree.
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

# FlagTree (triton fork) for this runtime, pinned to the latest FlagOS daily
# build. The daily repo is a proxying Nexus index on resource.flagos.net (a .net
# host, reached directly). Bump FLAGTREE_PIN to move to a newer daily wheel.
#
# The pin ARG is deliberately NOT named FLAGTREE_VERSION. The runtime base ships
# a pip hook that, when a FLAGTREE_VERSION env var is set, tries to install bare
# `flagtree==<ver>` from flagos-pypi-hygon/hosted and aborts the build when that
# version is absent there. ARG values leak into every later RUN as env vars, so
# an ARG named FLAGTREE_VERSION fires that hook on the first `pip install` (the uv
# bootstrap below) and fails -- the daily wheel is published as
# `flagtree-hcu-dtk2610` on flagos-pypi-daily, never as bare `flagtree`. A
# distinct name keeps the base hook dormant so the explicit install below is the
# only FlagTree override.
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGTREE_PIN=0.7.1.dev20261206

# Packages the runtime base / side-dir already provide and that must never be
# reinstalled or clobbered: the base torch and numpy, and the FlagTree triton in
# the /opt/triton side-dir (not on the build-time sys.path). The list is written
# to a file and passed to every `uv pip install --excludes` below, which drops
# the named packages from resolution with no error even when a wheel requires
# them, so the base versions stay. Override the build-arg to tune the set.
ARG UV_EXCLUDE_PKGS="numpy torch triton"

# Bootstrap a uv new enough for --excludes (a cached no-op when the base image
# already ships one) and write the exclude list, one bare name per line.
RUN pip install --no-cache-dir -U --index-url "${EXTRA_PYPI}" uv \
    && printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt \
    && cat /etc/flagos-uv-excludes.txt

# FlagTree (triton) for dtk2610, pinned to the latest daily wheel and installed
# on top of the base's /opt/triton FlagTree. --no-deps keeps the base torch/numpy
# untouched -- FlagTree is a self-contained triton fork whose runtime deps are
# already in the base. The pinned flagtree-hcu-dtk2610 distribution name is not
# `triton`, so the shared --excludes list does not block it; the daily index is a
# proxying Nexus repo on resource.flagos.net, reached directly.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages --no-deps \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --allow-insecure-host resource.flagos.net \
        "flagtree-hcu-dtk2610==${FLAGTREE_PIN}"

# Vendor DAS vLLM (ROCm/HIP build). Deps-on so vLLM's pure-Python requirements
# resolve from the extra mirror; the base's vendor torch 2.13.0 already satisfies
# the wheel's torch line, so uv keeps it and the baked matrix stands. --excludes
# drops numpy/torch/triton from resolution, so the FlagTree triton in /opt/triton
# is kept instead of a fresh generic triton (this replaces PYTHONPATH=/opt/triton).
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${DTK_INDEX_URL}" --allow-insecure-host pypi.sourcefind.cn \
        --extra-index-url "${EXTRA_PYPI}" \
        "vllm==${VLLM_VERSION}"

# aiter kernel library for the ROCm vLLM backend, pinned to the matching
# dtk2610/torch2130 build from the same nightly index.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${DTK_INDEX_URL}" --allow-insecure-host pypi.sourcefind.cn \
        --extra-index-url "${EXTRA_PYPI}" \
        "aiter==${AITER_VERSION}"

# flagos-optest test-harness deps (installed last): the optest operator tests
# run under pytest, and distro is an optest runtime requirement. Both are
# pure-Python; --excludes keeps the base numpy/torch and the /opt/triton
# FlagTree triton out of resolution. Generic packages, so they resolve from the
# public China mirror rather than the DTK nightly index.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        "pytest>=7.1.0" \
        "distro>=1.9.0"

WORKDIR /workspace
