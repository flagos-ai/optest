# image-tag: vllm0.33.0-thead-ppu-zw810e-ppu2.2.1
# runner-backend: PPU-ZW810E
# SPDX-License-Identifier: Apache-2.0
#
# Standalone T-Head PPU (ZW810E) vLLM image (vendor-official vllm_sail stack).
#
# Built FROM the FlagOS T-Head ppu2.2.1 runtime (Python 3.12, torch 2.13.0),
# which already provides the PPU torch stack, triton and flag_gems. T-Head ships
# vLLM as prebuilt PPU wheels on the FlagOS flagos-pypi-thead repo
# (resource.flagos.net) -- real-device vllm 0.33.0+v0.1.0.ppu2.2.1, the vllm_sail
# 0.33.0+ppu2.2.1 platform plugin, and the deep_gemm 1.1.0+v1.1.0.ppu2.2.1 kernels
# -- each a cp312 wheel built against torch 2.13.0 for ppu2.2.1, installed by
# direct URL. vllm_sail / deep_gemm install --no-deps to leave the base PPU torch
# stack untouched; vLLM installs deps-on so its pure-Python requirements (regex,
# transformers, ...) resolve.
# Every install uses `uv pip install --excludes` to drop numpy/torch/triton from
# resolution, so the base PPU torch/numpy and the FlagTree triton in the
# /opt/triton side-dir are kept rather than pulled or clobbered -- this replaces
# the old PYTHONPATH=/opt/triton workaround. scikit-learn / xgboost are the
# pure-Python extras vllm_sail needs. vllm_sail auto-registers as the platform
# plugin, so VLLM_PLUGINS is left unset.
#
# FlagTree (the triton fork) is updated on top of the base: the pinned PPU build
# flagtree-ppu==0.7.1.dev20261206 is installed --no-deps from the FlagOS daily
# index (resource.flagos.net, a proxying Nexus repo, hence --allow-insecure-host).
# `triton` stays in the exclude list so no later resolve pulls a generic triton
# over the pinned FlagTree.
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

ARG VLLM_WHEEL=https://resource.flagos.net/repository/flagos-pypi-thead/packages/vllm/0.33.0%2Bv0.1.0.ppu2.2.1/vllm-0.33.0%2Bv0.1.0.ppu2.2.1-cp312-cp312-linux_x86_64.whl
ARG VLLM_SAIL_WHEEL=https://resource.flagos.net/repository/flagos-pypi-thead/packages/vllm-sail/0.33.0%2Bppu2.2.1/vllm_sail-0.33.0%2Bppu2.2.1-cp312-cp312-linux_x86_64.whl
ARG DEEP_GEMM_WHEEL=https://resource.flagos.net/repository/flagos-pypi-thead/packages/deep-gemm/1.1.0%2Bv1.1.0.ppu2.2.1/deep_gemm-1.1.0%2Bv1.1.0.ppu2.2.1-cp312-cp312-linux_x86_64.whl
# The flagos-pypi-thead PEP 503 index (the FLAGOS_<VENDOR>_INDEX_URL convention;
# see container/README.md "Vendor package indexes"). It is a hosted-only Nexus
# repo: it serves T-Head's own wheels but answers HTTP 500 (not 404) for any
# package it does not host, so it CANNOT be a resolving --index-url -- a generic
# transitive dep like `packaging` would abort the resolve. This image therefore
# pins the three T-Head wheels by exact direct URL above and resolves their
# generic pure-Python deps from the China mirror (EXTRA_PYPI). The ARG is kept as
# the documented name-based index for overrides / future use.
ARG FLAGOS_THEAD_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-thead/simple
ARG EXTRA_PYPI=https://mirrors.aliyun.com/pypi/simple

# FlagTree (triton fork) for this runtime, pinned to the latest FlagOS daily
# build. The daily repo is a proxying Nexus index on resource.flagos.net (a .net
# host, reached directly). Bump FLAGTREE_PIN to move to a newer daily wheel.
#
# The pin ARG is deliberately NOT named FLAGTREE_VERSION. The runtime base ships
# a pip hook that, when a FLAGTREE_VERSION env var is set, tries to install bare
# `flagtree==<ver>` from flagos-pypi-thead/hosted and aborts the build when that
# version is absent there. ARG values leak into every later RUN as env vars, so
# an ARG named FLAGTREE_VERSION fires that hook on the first `pip install` (the uv
# bootstrap below) and fails -- the daily wheel is published as `flagtree-ppu` on
# flagos-pypi-daily, never as bare `flagtree`. A distinct name keeps the base hook
# dormant so the explicit install below is the only FlagTree override.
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

# FlagTree (triton) for ppu2.2.1, pinned to the latest daily wheel and installed
# on top of the base's /opt/triton FlagTree. --no-deps keeps the base PPU
# torch/numpy untouched -- FlagTree is a self-contained triton fork whose runtime
# deps are already in the base. The pinned flagtree-ppu distribution name is not
# `triton`, so the shared --excludes list does not block it; the daily index is a
# proxying Nexus repo on resource.flagos.net, reached directly.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages --no-deps \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --allow-insecure-host resource.flagos.net \
        "flagtree-ppu==${FLAGTREE_PIN}"

# vllm_sail / deep_gemm are thin PPU plugins: install --no-deps so their torch
# pins never swap the base PPU torch/torchvision/torchaudio the runtime ships.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages --no-deps \
        --excludes /etc/flagos-uv-excludes.txt \
        --allow-insecure-host resource.flagos.net \
        "${VLLM_SAIL_WHEEL}" \
        "${DEEP_GEMM_WHEEL}"

# vLLM with its dependencies, so the pure-Python requirements `import vllm` pulls
# in (regex, transformers, fastapi, ...) are present -- installing it --no-deps
# made the verify fail on `No module named 'regex'`. --excludes keeps the base
# PPU torch, base numpy and the /opt/triton FlagTree triton out of resolution, so
# this resolve only adds the missing pure-Python packages. The vLLM wheel itself
# is the pinned direct URL (fetched from resource.flagos.net, hence
# --allow-insecure-host); its generic deps resolve from the China mirror as the
# single index. The flagos-pypi-thead /simple index is deliberately NOT used as a
# resolving index here: it is hosted-only and returns HTTP 500 for packages it
# does not host, so querying it for a generic dep (`packaging`) aborts the build.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        "${VLLM_WHEEL}"

# scikit-learn / xgboost that vllm_sail needs at run time. numpy is in the
# exclude list, so neither can pull the NumPy 2 ABI over the base ppu2.2 torch's
# numpy 1.26 -- the earlier explicit `numpy<2` install target is no longer
# needed. xgboost 3.3.0 is the python>=3.12 pin.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        "scikit-learn>=1.5,<2.0" \
        "xgboost==3.3.0"

# flagos-optest test-harness deps (installed last): the optest operator tests
# run under pytest, and distro is an optest runtime requirement. Both are
# pure-Python; --excludes keeps the base numpy/torch and the /opt/triton
# FlagTree triton out of resolution.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        "pytest>=7.1.0" \
        "distro>=1.9.0"

WORKDIR /workspace
