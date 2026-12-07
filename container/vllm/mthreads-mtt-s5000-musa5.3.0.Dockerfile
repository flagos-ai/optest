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
# FlagTree (the triton fork) is updated on top of the base: the pinned MUSA
# 5.3.0 build flagtree-mthreads-musa5-3-0==0.7.1.dev20261206 is installed
# --no-deps from the FlagOS daily index (resource.flagos.net, a proxying Nexus
# repo, hence --allow-insecure-host). `triton` stays in the exclude list so no
# later resolve pulls a generic triton over the pinned FlagTree.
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

# FlagTree (triton fork) for this runtime, pinned to the latest FlagOS daily
# build. The daily repo is a proxying Nexus index on resource.flagos.net (a .net
# host, reached directly). Bump FLAGTREE_PIN to move to a newer daily wheel.
#
# The pin ARG is deliberately NOT named FLAGTREE_VERSION. The runtime base ships
# a pip hook that, when a FLAGTREE_VERSION env var is set, tries to install bare
# `flagtree==<ver>` from flagos-pypi-mthreads/hosted and aborts the build when
# that version is absent there. ARG values leak into every later RUN as env vars,
# so an ARG named FLAGTREE_VERSION fires that hook on the first `pip install` (the
# uv bootstrap below) and fails -- the daily wheel is published as
# `flagtree-mthreads-musa5-3-0` on flagos-pypi-daily, never as bare `flagtree`. A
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

# FlagTree (triton) for musa5.3.0, pinned to the latest daily wheel and installed
# on top of the base's /opt/triton FlagTree. --no-deps keeps the base MUSA
# torch/torch_musa/numpy untouched -- FlagTree is a self-contained triton fork
# whose runtime deps are already in the base. The pinned flagtree-mthreads-musa5-3-0
# distribution name is not `triton`, so the shared --excludes list does not block
# it; the daily index is a proxying Nexus repo on resource.flagos.net, reached
# directly.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages --no-deps \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --allow-insecure-host resource.flagos.net \
        "flagtree-mthreads-musa5-3-0==${FLAGTREE_PIN}"

# Vendor MUSA vLLM + the vllm_musa platform plugin, by direct wheel URL. Deps-on
# so vLLM's pure-Python requirements resolve from the flagos-pypi-mthreads index
# (extra China mirror for the rest); the base's MUSA torch already satisfies the
# wheel's torch line, so uv keeps it. --excludes drops numpy/torch/triton from
# resolution so the /opt/triton FlagTree triton is kept instead of a fresh generic
# triton (this replaces PYTHONPATH=/opt/triton). vllm_musa auto-registers the MUSA
# platform (VLLM_PLUGINS unset).
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${MTHREADS_INDEX_URL}" \
        --extra-index-url "${EXTRA_PYPI}" \
        --allow-insecure-host resource.flagos.net \
        "${VLLM_WHEEL}" \
        "${VLLM_MUSA_WHEEL}"

# flagos-optest test-harness deps (installed last): the optest operator tests
# run under pytest, and distro is an optest runtime requirement. Both are
# pure-Python; --excludes keeps the base numpy/torch and the /opt/triton
# FlagTree triton out of resolution. Generic packages, so they resolve from the
# public China mirror rather than the MUSA index.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        "pytest>=7.1.0" \
        "distro>=1.9.0"

WORKDIR /workspace
