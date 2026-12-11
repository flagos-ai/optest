# image-tag: sglang0.5.18-enflame-s60-tops1.9.29
# runner-backend: S60
# SPDX-License-Identifier: Apache-2.0
#
# Standalone Enflame S60 SGLang image (FlagOS repacked wheels).
#
# Adapted from container/sglang/hygon-bw1000-dtk26.04.Dockerfile per direction
# ("reference hygon's sglang/megatron, point the runtime at enflame-tops1.9.29 and
# swap the vendor pypi to the enflame suffix"). Same shape: install the FlagOS
# repacked srt_empty wheel sglang==<ver>+flagos from the Enflame vendor index, then
# the backend-agnostic sgl_kernel import-face shim and the vendor compressed-tensors
# dep. torch / triton (FlagTree) / flag_gems come from the enflame runtime base.
# FlagTree IS re-pinned on top of the base: the tops1.9.29 daily build
# flagtree-enflame==0.7.1.dev20261207 REPLACES the base's /opt/flagtree tree via the
# repo-wide staging-and-swap convention (see AGENTS.md "FlagTree Install
# Convention"). FlagGems is intentionally left at the base version -- only the vLLM
# images re-pin flag_gems. `uv pip install --excludes` drops numpy/torch/triton from
# resolution so the base torch/numpy and the pinned /opt/flagtree FlagTree are kept.
# Like hygon sglang, the FlagOS vendor index is used as a plain --index-url without
# --allow-insecure-host.
#
# KNOWN-BLOCKED (build run 48015525174, 2026-12-08): flagos-pypi-enflame does NOT
# publish the sglang / sgl-kernel-shim wheels this recipe needs -- `/simple/sglang/`
# and `/simple/sgl-kernel-shim/` both return HTTP 404 (while `vllm` and
# `megatron-core` are 200, so the enflame vLLM and megatron images build green). The
# step-17 install therefore fails with uv "no version of sglang==0.5.18+flagos". The
# versions below are hygon's reference pins (sglang 0.5.18, compressed-tensors
# 0.17.0+flagos); the enflame distribution name / version may also differ. This image
# is kept as a ready seed: it builds unchanged once FlagOS publishes sglang(+flagos)
# and sgl-kernel-shim on flagos-pypi-enflame -- confirm the exact enflame pins then.
# The enflame index is a benign 404-style hosted-only repo, safe as --index-url
# (proven by the green vLLM / megatron builds), so no index-wiring change is needed.
#
# Verify goal: `import torch` and `import sglang` with no error.
#
# See container/README.md "Standalone per-vendor Dockerfiles".

ARG BASE_IMAGE=harbor.baai.ac.cn/flagos-runtime/flagos-runtime-enflame-tops1.9.29:2.3.0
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

ARG SGLANG_VERSION=0.5.18
ARG FLAGOS_PYPI=https://resource.flagos.net/repository/flagos-pypi-enflame/simple
ARG EXTRA_PYPI=https://mirrors.cloud.tencent.com/pypi/simple

# FlagTree (triton fork) for this runtime, pinned to the latest FlagOS daily build.
# The daily repo is a proxying Nexus index on resource.flagos.net (a .net host,
# reached directly). Bump FLAGTREE_PIN to move to a newer daily wheel.
#
# The pin ARG is deliberately NOT named FLAGTREE_VERSION. The runtime base ships a
# pip hook that, when a FLAGTREE_VERSION env var is set, tries to install bare
# `flagtree==<ver>` from the base's flagos-pypi index and aborts the build when that
# version is absent there. ARG values leak into every later RUN as env vars, so an
# ARG named FLAGTREE_VERSION fires that hook on the first `pip install` (the uv
# bootstrap below) and fails -- the daily wheel is published as `flagtree-enflame`
# on flagos-pypi-daily, never as bare `flagtree`. A distinct name keeps the base
# hook dormant so the explicit install below is the only FlagTree override.
ARG FLAGOS_DAILY_INDEX_URL=https://resource.flagos.net/repository/flagos-pypi-daily/simple
ARG FLAGTREE_PIN=0.7.1.dev20261207

# Packages the runtime base already provides and that must never be reinstalled or
# clobbered: base torch/numpy and the FlagTree triton in /opt/flagtree. Written
# one-per-line and passed to every `uv pip install --excludes`.
ARG UV_EXCLUDE_PKGS="numpy torch triton"

# Bootstrap a uv new enough for --excludes and write the exclude list.
RUN pip install --no-cache-dir -U --index-url "${EXTRA_PYPI}" uv \
    && printf '%s\n' ${UV_EXCLUDE_PKGS} > /etc/flagos-uv-excludes.txt \
    && cat /etc/flagos-uv-excludes.txt

# FlagTree (triton) for tops1.9.29: REPLACE the base's /opt/flagtree tree with the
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
        "flagtree-enflame==${FLAGTREE_PIN}"; \
    rm -fr /opt/flagtree; \
    mv /opt/flagtree.new /opt/flagtree

# Activate the pinned FlagTree: prepend /opt/flagtree to PYTHONPATH so the staged
# tree wins over any base-image FlagTree, matching the ops-test upgrade step.
ENV PYTHONPATH=/opt/flagtree:${PYTHONPATH}

# SGLang: the FlagOS repacked srt_empty wheel (+flagos), with scipy pinned below the
# numpy-2 boundary (numpy is excluded, so it stays on the base 1.26 ABI). The +flagos
# pin is mandatory: a bare sglang==<ver> would fall through to the public wheel and
# pull a generic torch over the vendor torch.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        "sglang==${SGLANG_VERSION}+flagos" \
        "scipy<1.18"

# sgl_kernel import-face shim (distribution sgl-kernel-shim, module sgl_kernel) that
# sglang imports unconditionally. Backend-agnostic; its version matches sglang.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        "sgl-kernel-shim==${SGLANG_VERSION}"

# Vendor-conditional app dep (hygon's deps_app.sglang0.5.18 was compressed-tensors
# 0.17.0+flagos). TODO: confirm the enflame deps_app set/pin once the index is online.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${FLAGOS_PYPI}" --extra-index-url "${EXTRA_PYPI}" \
        "compressed-tensors==0.17.0+flagos"

# flagos-optest test-harness deps (installed last): pytest for the operator tests,
# distro as an optest runtime requirement. Both pure-Python; --excludes keeps the
# base stack and /opt/flagtree out of resolution. Generic packages, so they resolve
# from the public China mirror rather than the FlagOS vendor index.
RUN uv pip install \
        --python "$(command -v python3 || command -v python)" \
        --no-cache --break-system-packages \
        --index-strategy unsafe-best-match \
        --excludes /etc/flagos-uv-excludes.txt \
        --index-url "${EXTRA_PYPI}" \
        "pytest>=7.1.0" \
        "distro>=1.9.0"

WORKDIR /workspace
