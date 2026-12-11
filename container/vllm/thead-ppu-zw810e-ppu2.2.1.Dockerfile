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
# resolution, so the base PPU torch/numpy and the pinned FlagTree triton in the
# /opt/flagtree tree are kept rather than pulled or clobbered. scikit-learn /
# xgboost are the pure-Python extras vllm_sail needs. vllm_sail auto-registers as
# the platform plugin, so VLLM_PLUGINS is left unset.
#
# FlagTree (the triton fork) is pinned on top of the base: the PPU daily build
# flagtree-ppu==0.7.1.dev20261207 REPLACES the base's /opt/flagtree tree via the
# repo-wide staging-and-swap convention (see AGENTS.md "FlagTree Install
# Convention"): install --no-deps into /opt/flagtree.new from the FlagOS daily
# index (resource.flagos.net, a proxying Nexus repo, hence --allow-insecure-host),
# then swap it over the old /opt/flagtree only on success. /opt/flagtree is
# prepended to PYTHONPATH so the pin wins over any base tree; a direct
# site-packages install would be shadowed by /opt/flagtree and never apply.
#
# Verify goal: `import torch`, `import vllm`, `import vllm_sail` and
# `import flag_gems` with no error.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-thead-ppu2.2.1:2.3.0
FROM ${BASE_IMAGE}

# Build-time proxy, sourced by the container-build workflow from the runner's
# /etc/actions-runner-proxy.env and relayed as name-only --build-args (kept out
# of the log). ARG (not ENV) keeps the proxy and its credentials out of the image.
ARG http_proxy=
ARG https_proxy=
ARG no_proxy=

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# Large vendor / FlagOS wheels download from slow or occasionally flaky vendor
# indexes; raise uv's 30s default per-request timeout (ENV, so every uv pip
# install below inherits it) so a slow body read is not cut off mid-stream.
ENV UV_HTTP_TIMEOUT=600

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
ARG FLAGTREE_PIN=0.7.1.dev20261207

# Packages the runtime base / side-dir already provide and that must never be
# reinstalled or clobbered: the base torch and numpy, and the FlagTree triton in
# the /opt/flagtree tree (activated via PYTHONPATH, not on the build-time
# sys.path). The list is written to a file and passed to every
# `uv pip install --excludes` below, which drops the named packages from
# resolution with no error even when a wheel requires them, so the base versions
# stay. Override the build-arg to tune the set.
ARG UV_EXCLUDE_PKGS="numpy torch triton"

# Bootstrap a uv new enough for --excludes (a cached no-op when the base image
# already ships one) and write the exclude list, one bare name per line.
RUN pip install --no-cache-dir -U --index-url "${EXTRA_PYPI}" uv \
    && printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt \
    && cat /etc/flagos-uv-excludes.txt

# FlagTree (triton) for ppu2.2.1: REPLACE the base's /opt/flagtree tree with the
# pinned daily wheel, via the repo-wide staging-and-swap convention (AGENTS.md
# "FlagTree Install Convention", the same mechanism as the ops-test "Upgrade
# configured packages" step). Install --no-deps into /opt/flagtree.new -- FlagTree
# is a self-contained triton fork whose runtime deps the base already provides --
# then swap it over /opt/flagtree only after the install succeeds, so a failure
# leaves the old tree intact. --no-deps resolves nothing, so no --excludes /
# --index-strategy is needed here.
RUN set -eux; \
    rm -fr /opt/flagtree.new; \
    uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --no-deps \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --allow-insecure-host resource.flagos.net \
        --target /opt/flagtree.new \
        "flagtree-ppu==${FLAGTREE_PIN}"; \
    rm -fr /opt/flagtree; \
    mv /opt/flagtree.new /opt/flagtree

# Activate the pinned FlagTree: prepend /opt/flagtree to PYTHONPATH so the staged
# tree wins over any base-image FlagTree, matching the ops-test upgrade step.
ENV PYTHONPATH=/opt/flagtree:${PYTHONPATH}

# FlagGems upgrade: replace the base image's flag_gems with the pinned FlagOS
# daily build (repos.yaml defaults.deps.flag-gems, priority 200, no_deps).
# flag_gems is a normal site-packages package (py3-none-any), not the
# /opt/flagtree tree, so a plain --no-deps install takes effect directly over
# the base copy; --no-deps keeps its torch/triton requirements satisfied by the
# base stack and the pinned /opt/flagtree FlagTree. Bump FLAGGEMS_PIN for a
# newer daily wheel. See AGENTS.md "FlagGems overlay".
ARG FLAGGEMS_PIN=5.5.0.dev20261206
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages --no-deps \
        --index-url "${FLAGOS_DAILY_INDEX_URL}" \
        --allow-insecure-host resource.flagos.net \
        "flag-gems==${FLAGGEMS_PIN}"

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
# PPU torch, base numpy and the /opt/flagtree FlagTree triton out of resolution, so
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

# T-Head PPU native benchmark reference kernels, moved from the FlagGems-vllm
# `thead` extra (so the image alone carries them and the extra no longer re-pins
# them at target install). These are the PPU operator / attention references the
# benchmark baselines call: flash_mla, pla, acext, flash_attn and flash_attn_3.
# All are prebuilt cp312 wheels from T-Head's flytiger eco index
# (pkg.flytiger-eco.com, a China vendor host reached directly with valid TLS, so
# no --allow-insecure-host), built for cu130/torch2.13.0 to match the base PPU
# torch 2.13.0 ABI. --no-deps so none swaps the base PPU torch/numpy; --excludes
# is the file-wide convention (a no-op under --no-deps). Installed after the vLLM
# resolve so that deps-on step cannot re-pin flash_attn.
#
# UV_SKIP_WHEEL_FILENAME_CHECK=1 is required: each flytiger wheel's filename
# local-version is the build tag (+cu130torch2.13.0ubuntu2404oe) while its METADATA
# Version is the vendor release (flash_mla +v1.1.0.ppu2.2.1, etc.), and uv rejects
# that mismatch as a malformed wheel unless the check is disabled. bash (the RUN
# shell) scopes the env var to this one command.
ARG FLASH_MLA_WHEEL=https://pkg.flytiger-eco.com/artifactory/pypi_generic/flash_mla/2.1.0+v1.1.0.ppu2.2.1/flash_mla-2.1.0+cu130torch2.13.0ubuntu2404oe-cp312-cp312-linux_x86_64.whl#sha256=c7da086f5c406f8292285fe26e963f048d2f319bfa5a971569e303317d892507
ARG PLA_WHEEL=https://pkg.flytiger-eco.com/artifactory/pypi_generic/pla/1.0.0+v0.1.0.ppu2.2.0/pla-1.0.0+cu130torch2.13.0ubuntu2404oe-cp312-cp312-linux_x86_64.whl#sha256=591438e54ad63157ea3f4796d11c1bb3584b893a11821252abb9e6dd46d6b3c0
ARG ACEXT_WHEEL=https://pkg.flytiger-eco.com/artifactory/pypi_generic/acext/1.1.0+v0.2.0.ppu2.2.0/acext-1.1.0+cu130torch2.13.0ubuntu2404oe-cp312-cp312-linux_x86_64.whl#sha256=558bd7c35c93f96d094fe80845ac8c6afd6e5957da8bff3dc875be4fc2b463bf
ARG FLASH_ATTN_WHEEL=https://pkg.flytiger-eco.com/artifactory/pypi_generic/flash_attn/2.8.2+v1.0.0.ppu2.2.1/flash_attn-2.8.2+cu130torch2.13.0ubuntu2404oe-cp312-cp312-linux_x86_64.whl#sha256=ef3f1c667de486aadfbb1f6ca775272d67667924198fc6f8e9c15f500e446d0b
ARG FLASH_ATTN_3_WHEEL=https://pkg.flytiger-eco.com/artifactory/pypi_generic/flash_attn_3/3.0.0+v0.2.0.ppu2.2.1/flash_attn_3-3.0.0+cu130torch2.13.0ubuntu2404oe-cp312-cp312-linux_x86_64.whl#sha256=4d625b145ab0aeca4046e5e16cad0b572be1db1efaa547701a69cfb8853ba90c
RUN UV_SKIP_WHEEL_FILENAME_CHECK=1 uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages --no-deps \
        --excludes /etc/flagos-uv-excludes.txt \
        "${FLASH_MLA_WHEEL}" \
        "${PLA_WHEEL}" \
        "${ACEXT_WHEEL}" \
        "${FLASH_ATTN_WHEEL}" \
        "${FLASH_ATTN_3_WHEEL}"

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
# pure-Python; --excludes keeps the base numpy/torch and the /opt/flagtree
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
